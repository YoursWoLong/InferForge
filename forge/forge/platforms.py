from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

_JETSON_HINTS = ("orin", "xavier", "tegra", "jetson", "thor")


def _detect_integrated(props, name: str) -> bool:
    """区分独立显卡与 Jetson 这类 CPU/GPU 共享内存的设备。

    torch 2.1+ 提供 is_integrated；老版本退回平台特征判断，
    避免在 Jetson 上按独立显存的公式算 KV 预算把系统内存吃穿。
    """
    flag = getattr(props, "is_integrated", None)
    if flag is not None:
        return bool(flag)
    if os.path.exists("/etc/nv_tegra_release"):
        return True
    lowered = name.lower()
    return any(hint in lowered for hint in _JETSON_HINTS)


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    capability: tuple[int, int]
    total_memory: int
    sm_count: int
    integrated_memory: bool
    torch_version: str = ""
    cuda_version: str = ""

    @property
    def arch(self) -> str:
        return f"{self.capability[0]}.{self.capability[1]}"

    @property
    def sm_tag(self) -> str:
        return f"sm_{self.capability[0]}{self.capability[1]}"

    @property
    def total_memory_gb(self) -> float:
        return self.total_memory / 1024**3

    @property
    def is_edge(self) -> bool:
        return self.integrated_memory

    @property
    def supports_fp16(self) -> bool:
        return self.capability >= (6, 0)

    @property
    def supports_bf16(self) -> bool:
        return self.capability >= (8, 0)

    @property
    def supports_fp8(self) -> bool:
        return self.capability >= (8, 9)

    @property
    def supports_dp4a(self) -> bool:
        return self.capability >= (6, 1)

    def resolve_dtype(self, dtype: str) -> str:
        dtype = dtype.lower().strip()
        aliases = {"fp16": "float16", "half": "float16", "bf16": "bfloat16"}
        dtype = aliases.get(dtype, dtype)
        if dtype == "auto":
            return "bfloat16" if self.supports_bf16 else "float16"
        if dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"不支持的 dtype: {dtype}")
        if dtype == "bfloat16" and not self.supports_bf16:
            raise ValueError(
                f"{self.name} ({self.sm_tag}) 不支持 BF16，请改用 float16"
            )
        if dtype == "float16" and not self.supports_fp16:
            raise ValueError(f"{self.name} 不支持 FP16")
        return dtype

    def recommend_runtime(self) -> dict:
        """给出与设备形态匹配的默认运行参数。

        这些是启动默认值，不是实测最优值；正式实验必须显式传参并记录。
        """
        if self.is_edge and self.total_memory_gb < 10:
            return {
                "max_num_seqs": 8,
                "max_num_batched_tokens": 1024,
                "max_model_len": 2048,
                "cuda_graph_sizes": "1,2,4",
                "gpu_memory_utilization": 0.75,
                "memory_reserve_mb": 2048,
            }
        if self.is_edge:
            return {
                "max_num_seqs": 16,
                "max_num_batched_tokens": 2048,
                "max_model_len": 4096,
                "cuda_graph_sizes": "1,2,4,8",
                "gpu_memory_utilization": 0.80,
                "memory_reserve_mb": 2048,
            }
        return {
            "max_num_seqs": 64,
            "max_num_batched_tokens": 2048,
            "max_model_len": 4096,
            "cuda_graph_sizes": "1,2,4,8",
            "gpu_memory_utilization": 0.80,
            "memory_reserve_mb": 512,
        }

    def describe(self) -> str:
        kind = "integrated" if self.integrated_memory else "discrete"
        return (
            f"{self.name} | {self.sm_tag} | {self.total_memory_gb:.1f} GiB | "
            f"{self.sm_count} SMs | {kind}"
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "capability": list(self.capability),
            "arch": self.arch,
            "sm": self.sm_tag,
            "total_memory": self.total_memory,
            "total_memory_gb": round(self.total_memory_gb, 2),
            "sm_count": self.sm_count,
            "integrated_memory": self.integrated_memory,
            "supports_bf16": self.supports_bf16,
            "supports_fp8": self.supports_fp8,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
        }


def detect_device_profile(device_index: int = 0) -> DeviceProfile:
    if not torch.cuda.is_available():
        raise RuntimeError("检测不到可用的 NVIDIA CUDA GPU")
    props = torch.cuda.get_device_properties(device_index)
    major, minor = torch.cuda.get_device_capability(device_index)
    name = torch.cuda.get_device_name(device_index)
    return DeviceProfile(
        name=name,
        capability=(major, minor),
        total_memory=int(props.total_memory),
        sm_count=int(props.multi_processor_count),
        integrated_memory=_detect_integrated(props, name),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda or "",
    )


def cuda_arch_list(profile: DeviceProfile | None = None) -> str:
    """返回 TORCH_CUDA_ARCH_LIST 兼容的架构串。"""
    if profile is None:
        if not torch.cuda.is_available():
            raise RuntimeError("无 CUDA 设备时无法自动推断架构，请显式设置 FORGE_CUDA_ARCHS")
        major, minor = torch.cuda.get_device_capability(0)
        return f"{major}.{minor}"
    return profile.arch
