from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

INT4_MIN, INT4_MAX = -8, 7
INT8_MIN, INT8_MAX = -127, 127

DEFAULT_GROUP_SIZE = 128
SUPPORTED_BITS = (4, 8)


def quant_range(bits: int) -> tuple[int, int]:
    if bits == 4:
        return INT4_MIN, INT4_MAX
    if bits == 8:
        return INT8_MIN, INT8_MAX
    raise ValueError(f"只支持 4bit / 8bit 权重，收到 {bits}")


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """把 [..., K] 的 int4 值（[-8, 7]）压成 [..., K//2] 的 uint8，低半字节在前。"""
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"int4 打包要求 K 为偶数，当前 K={q.shape[-1]}")
    shifted = q.to(torch.int16) & 0xF
    low = shifted[..., 0::2].to(torch.int16)
    high = shifted[..., 1::2].to(torch.int16)
    packed = low | (high << 4)
    return packed.to(torch.uint8).contiguous()


def unpack_int4(packed: torch.Tensor, k: int) -> torch.Tensor:
    """pack_int4 的逆操作，输出 [..., K] 的有符号 int4（以 int8 承载）。"""
    raw = packed.to(torch.int16)
    low = raw & 0xF
    high = (raw >> 4) & 0xF
    values = torch.empty(
        raw.shape[:-1] + (raw.shape[-1] * 2,), dtype=torch.int16, device=raw.device
    )
    values[..., 0::2] = low
    values[..., 1::2] = high
    values = torch.where(values >= 8, values - 16, values)
    return values[..., :k].to(torch.int8)


def group_count(k: int, group_size: int) -> int:
    if group_size in (-1, 0):
        return 1
    if group_size < 0:
        raise ValueError(f"非法 group_size: {group_size}")
    if k % group_size != 0:
        raise ValueError(f"K={k} 不能被 group_size={group_size} 整除")
    return k // group_size


def _group_absmax(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    n, k = weight.shape
    if group_size in (-1, 0):
        return weight.abs().amax(dim=1, keepdim=True)
    return weight.abs().view(n, k // group_size, group_size).amax(dim=2)


@dataclass
class QuantTensors:
    """一份量化权重在框架内部的 canonical 表示，与任何 GPU 的具体排布无关。"""

    qweight: torch.Tensor
    scales: torch.Tensor
    bits: int
    group_size: int
    zeros: torch.Tensor | None = None

    def numel(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if self.zeros is not None:
            total += self.zeros.numel() * self.zeros.element_size()
        return total


def quantize_weight(
    weight: torch.Tensor, bits: int, group_size: int = DEFAULT_GROUP_SIZE
) -> QuantTensors:
    """对称 per-group 量化。weight 形状 [N, K]，输出沿 K 分组。"""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"只支持 4bit / 8bit，收到 {bits}")
    if weight.dim() != 2:
        raise ValueError(f"权重量化只接受 2D 张量，收到 {tuple(weight.shape)}")
    n, k = weight.shape
    qmin, qmax = quant_range(bits)
    groups = group_count(k, group_size)
    w = weight.detach().float()
    absmax = _group_absmax(w, group_size).clamp(min=1e-8)
    scales = absmax / float(qmax)

    if groups == 1:
        scaled = w / scales.reshape(n, 1)
    else:
        scaled = w.view(n, groups, group_size) / scales.unsqueeze(2)
    q = scaled.round().clamp(qmin, qmax).to(torch.int8)
    q = q.view(n, k)

    packed = pack_int4(q) if bits == 4 else q.contiguous()
    return QuantTensors(
        qweight=packed,
        scales=scales.to(torch.float32).contiguous(),
        bits=bits,
        group_size=group_size,
        zeros=None,
    )


def dequantize_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    k: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    q = unpack_int4(qweight, k) if bits == 4 else qweight.to(torch.int8)
    n = q.shape[0]
    groups = group_count(k, group_size)
    w = q.to(torch.float32)
    if groups == 1:
        w = w * scales.to(torch.float32).reshape(n, 1)
    else:
        w = w.view(n, groups, group_size) * scales.to(torch.float32).unsqueeze(2)
        w = w.view(n, k)
    return w.to(dtype) if dtype is not None else w


def packed_k(k: int, bits: int) -> int:
    return k // 2 if bits == 4 else k


def scale_shape(n: int, k: int, group_size: int) -> tuple[int, int]:
    return (n, group_count(k, group_size))


@dataclass
class QuantFormat:
    """checkpoint 里记录的格式信息，用于跨平台重建同一份权重。"""

    bits: int
    group_size: int
    symmetric: bool = True
    layout: str = "row_major_packed_v1"
    version: int = 1

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "layout": self.layout,
            "bits": self.bits,
            "group_size": self.group_size,
            "symmetric": self.symmetric,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QuantFormat":
        version = int(data.get("version", 1))
        if version != 1:
            raise ValueError(f"不支持的量化 checkpoint 版本: {version}")
        return cls(
            bits=int(data["bits"]),
            group_size=int(data["group_size"]),
            symmetric=bool(data.get("symmetric", True)),
            layout=str(data.get("layout", "row_major_packed_v1")),
            version=version,
        )


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
