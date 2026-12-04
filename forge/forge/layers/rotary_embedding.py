from __future__ import annotations

import torch
import torch.nn as nn

from forge.layers.ops import rotary_embedding as apply_rope


def _inv_freq(head_dim: int, base: float, scaling: dict | None) -> torch.Tensor:
    dim = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (dim / head_dim))
    if not scaling:
        return inv_freq

    kind = scaling.get("rope_type", scaling.get("type"))
    if kind in (None, "default"):
        return inv_freq
    if kind == "linear":
        return inv_freq / float(scaling["factor"])
    if kind == "llama3":
        factor = float(scaling["factor"])
        low = float(scaling.get("low_freq_factor", 1.0))
        high = float(scaling.get("high_freq_factor", 4.0))
        original = float(scaling.get("original_max_position_embeddings", 8192))


        wavelength = 2 * torch.pi / inv_freq
        low_wavelength = original / low
        high_wavelength = original / high
        scaled = torch.where(
            wavelength < high_wavelength,
            inv_freq,
            torch.where(
                wavelength > low_wavelength,
                inv_freq / factor,
                (1 - (original / wavelength - low) / (high - low)) * inv_freq / factor
                + ((original / wavelength - low) / (high - low)) * inv_freq,
            ),
        )
        return scaled
    raise ValueError(f"不支持的 rope_scaling: {kind}")


def resolve_rope_config(config) -> tuple[float, dict | None]:
    """从 HF config 取 (rope_theta, rope_scaling)。

    transformers 5.x 把 rope_theta 收进了 rope_parameters（`config.rope_theta`
    不再存在），4.x 则是独立字段 + 单独的 rope_scaling。这里同时兼容两者，
    否则所有非 10000 的模型（Qwen3 用 1e6）都会静默退化成默认频率。
    """
    params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if not isinstance(params, dict):
        params = {}
    base = getattr(config, "rope_theta", None)
    if base is None:
        base = params.get("rope_theta", 10000.0)
    scaling = {k: v for k, v in params.items() if k != "rope_theta" and v is not None}
    # "default" 类型没有额外参数，等价于不缩放
    if scaling.get("rope_type") == "default" and len(scaling) == 1:
        scaling = None
    return float(base), (scaling or None)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position: int,
        base: float = 10000.0,
        scaling: dict | None = None,
        mrope_section: list[int] | None = None,
        mrope_interleaved: bool = False,
    ):
        super().__init__()
        if rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim 必须为偶数，当前为 {rotary_dim}")
        inv_freq = _inv_freq(rotary_dim, base, scaling)
        positions = torch.arange(max_position, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer(
            "cos_sin_cache",
            torch.cat((freqs.cos(), freqs.sin()), dim=-1),
            persistent=False,
        )
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved

    def _apply_mrope(self, positions, query, key):
        half = self.rotary_dim // 2
        values = self.cos_sin_cache[positions]
        cos_axes, sin_axes = values[..., :half], values[..., half:]
        cos_parts = cos_axes.split(self.mrope_section, dim=-1)
        sin_parts = sin_axes.split(self.mrope_section, dim=-1)
        if self.mrope_interleaved:
            cos = torch.cat([part[i % 3] for i, part in enumerate(cos_parts)], dim=-1)
            sin = torch.cat([part[i % 3] for i, part in enumerate(sin_parts)], dim=-1)
        else:
            cos = torch.cat([part[i] for i, part in enumerate(cos_parts)], dim=-1)
            sin = torch.cat([part[i] for i, part in enumerate(sin_parts)], dim=-1)
        cos = torch.cat((cos, cos), dim=-1).unsqueeze(1)
        sin = torch.cat((sin, sin), dim=-1).unsqueeze(1)

        def rotate(x):
            rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1).float()
            return (x.float() * cos + rotated * sin).to(x.dtype)

        return rotate(query), rotate(key)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        if positions.ndim == 2:
            if self.mrope_section is None:
                raise ValueError("收到三轴位置，但模型没有配置 mrope_section")
            return self._apply_mrope(positions, query, key)
        apply_rope(positions, query, key, self.cos_sin_cache, is_neox=True)
        return query, key
