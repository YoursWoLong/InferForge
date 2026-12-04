from __future__ import annotations

import torch
import torch.nn as nn

from forge.quantization.base import QuantizeMethodBase, UnquantizedMethod
from forge.utils.loader import default_weight_loader


class _QuantizedLinear(nn.Module):
    """统一保存 prefix 与 quant_method，让加载器和分配器都能按名字定位。"""

    prefix: str = ""
    quant_group_size: int = -1
    _pre_quantized: bool = False

    def set_quant_method(self, method: QuantizeMethodBase) -> None:
        self.quant_method = method


class Linear(_QuantizedLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.weight.weight_loader = default_weight_loader
        self.quant_method: QuantizeMethodBase = UnquantizedMethod()
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        if self.bias is not None:
            self.bias.weight_loader = default_weight_loader

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


class QKVLinear(_QuantizedLinear):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        bias: bool = False,
    ):
        super().__init__()
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        out = self.q_size + 2 * self.kv_size
        self.weight = nn.Parameter(torch.empty(out, hidden_size))
        self.weight.weight_loader = self.weight_loader
        self.quant_method: QuantizeMethodBase = UnquantizedMethod()
        self.bias = nn.Parameter(torch.empty(out)) if bias else None
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader

    def shard_ranges(self, shard_id=None) -> list[tuple[int, int]]:
        """把 q/k/v（或已融合的整块）映射成输出维上的区间列表。"""
        if shard_id in (None, "q_proj", "q"):
            return [(0, self.q_size)]
        if shard_id in ("k_proj", "k"):
            return [(self.q_size, self.q_size + self.kv_size)]
        if shard_id in ("v_proj", "v"):
            return [(self.q_size + self.kv_size, self.q_size + 2 * self.kv_size)]
        raise ValueError(f"unknown shard_id={shard_id}")

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        start, end = self.shard_ranges(shard_id)[0]
        param.data.narrow(0, start, end - start).copy_(loaded)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


class MergedGateUpLinear(_QuantizedLinear):
    def __init__(self, in_features: int, intermediate_size: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.intermediate_size = intermediate_size
        self.weight = nn.Parameter(torch.empty(2 * intermediate_size, in_features))
        self.weight.weight_loader = self.weight_loader
        self.quant_method: QuantizeMethodBase = UnquantizedMethod()
        self.bias = nn.Parameter(torch.empty(2 * intermediate_size)) if bias else None
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader

    def shard_ranges(self, shard_id=None) -> list[tuple[int, int]]:
        mid = self.intermediate_size
        if shard_id in (None, "gate_proj", "gate", 0):
            return [(0, mid)]
        if shard_id in ("up_proj", "up", 1):
            return [(mid, 2 * mid)]
        raise ValueError(f"unknown shard_id={shard_id}")

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        start, end = self.shard_ranges(shard_id)[0]
        param.data.narrow(0, start, end - start).copy_(loaded)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)
