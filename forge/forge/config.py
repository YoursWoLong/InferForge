from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import AutoConfig

from forge.platforms import DeviceProfile, detect_device_profile


@dataclass
class Config:
    model: str
    # 以下运行参数留 None 时按设备形态取默认值（见 platforms.DeviceProfile）
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    cuda_graph_sizes: str | None = None

    block_size: int = 16
    enable_prefix_caching: bool = True
    enable_cuda_graphs: bool = True
    attention_backend: str = "auto"
    dtype: str = "auto"
    # 默认 False：与 transformers 一致，避免无意执行 Hub 上的自定义建模代码。
    # 若模型仓库确实需要 remote code，调用方显式传 trust_remote_code=True。
    trust_remote_code: bool = False

    # 统一量化入口：方法名、内联 spec 或配置文件路径（json/yaml）
    quant_config: object | None = None
    # 兼容旧接口，等价于 quant_config=<方法名>
    quantization: str | None = None
    # 预量化 checkpoint 目录，给出后跳过在线量化，直接加载打包权重
    quant_checkpoint: str | None = None

    memory_reserve_mb: int | None = None
    max_kv_cache_bytes: int | None = None

    eos: int = -1
    hf_config: object | None = None
    num_kv_heads: int = 0
    head_dim: int = 0
    num_layers: int = 0
    num_blocks: int = 0
    profile: DeviceProfile | None = field(default=None, repr=False)
    device_capability: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if self.block_size <= 0 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(f"block_size 必须是 2 的幂，当前为 {self.block_size}")

        if not torch.cuda.is_available():
            raise RuntimeError("forge 需要可用的 NVIDIA CUDA GPU")
        self.profile = detect_device_profile(0)
        self.device_capability = self.profile.capability
        self._fill_device_defaults()

        if self.max_num_batched_tokens <= 0 or self.max_num_seqs <= 0:
            raise ValueError("max_num_batched_tokens / max_num_seqs 必须为正数")
        if not 0.1 <= self.gpu_memory_utilization <= 0.95:
            raise ValueError(
                f"gpu_memory_utilization 应在 [0.1, 0.95]，当前为 {self.gpu_memory_utilization}"
            )
        if self.memory_reserve_mb < 0:
            raise ValueError("memory_reserve_mb 不能为负")
        if self.max_kv_cache_bytes is not None and self.max_kv_cache_bytes <= 0:
            raise ValueError("max_kv_cache_bytes 必须为正")

        self.attention_backend = self.attention_backend.lower().strip()
        if self.attention_backend not in ("auto", "cuda", "torch", "flash"):
            raise ValueError(f"不支持的 attention_backend: {self.attention_backend}")

        self.dtype = self.profile.resolve_dtype(self.dtype)
        if self.quantization:
            self.quantization = self.quantization.lower().strip()
            if self.quantization not in ("w8a16", "w8a8", "w4a16", "fp16"):
                raise ValueError(f"暂不支持量化: {self.quantization}")
        if self.quant_checkpoint and self.quant_config is None and not self.quantization:
            # 预量化 checkpoint 自带配置，这里不强制要求重复声明
            pass

        # model 既可以是本地目录，也可以是 "Qwen/Qwen3-0.6B" 这类 HF 仓库 id，
        # 都交给 transformers 解析，失败时换成一条能看懂的报错。
        try:
            self.hf_config = AutoConfig.from_pretrained(
                self.model, trust_remote_code=self.trust_remote_code
            )
        except OSError as exc:
            raise ValueError(
                f"无法加载模型 {self.model!r}：既不是可读的本地目录，"
                f"也不是能解析的 HF 仓库 id。"
            ) from exc
        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        self.max_model_len = min(
            self.max_model_len, int(text_config.max_position_embeddings)
        )
        self.num_kv_heads = text_config.num_key_value_heads
        self.head_dim = getattr(
            text_config,
            "head_dim",
            text_config.hidden_size // text_config.num_attention_heads,
        )
        self.num_layers = text_config.num_hidden_layers
        self.max_num_batched_tokens = max(self.max_num_batched_tokens, self.max_num_seqs)
        if getattr(self.hf_config, "model_type", "") in ("qwen2_vl", "qwen2_5_vl"):
            self.enable_prefix_caching = False

    def _fill_device_defaults(self) -> None:
        """未显式给出的运行参数按设备形态补默认值，并打印出来便于复现。"""
        recommended = self.profile.recommend_runtime()
        filled = []
        for name in (
            "max_num_batched_tokens",
            "max_num_seqs",
            "max_model_len",
            "gpu_memory_utilization",
            "cuda_graph_sizes",
        ):
            if getattr(self, name) is None:
                setattr(self, name, recommended[name])
                filled.append(name)
        if self.memory_reserve_mb is None:
            self.memory_reserve_mb = recommended["memory_reserve_mb"]
            filled.append("memory_reserve_mb")
        if filled:
            print(
                f"[forge] {self.profile.sm_tag} 默认参数: "
                + ", ".join(f"{n}={getattr(self, n)}" for n in filled),
                flush=True,
            )

    def resolve_dtype(self, dtype: str) -> str:
        return self.profile.resolve_dtype(dtype)

    @property
    def torch_dtype(self) -> torch.dtype:
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.dtype]

    def graph_batch_sizes(self) -> list[int]:
        sizes = sorted({int(x) for x in self.cuda_graph_sizes.split(",") if x.strip()})
        return [x for x in sizes if 0 < x <= self.max_num_seqs]
