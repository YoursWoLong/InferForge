from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizeMethodBase:
    """量化方法的生命周期接口。

    与 vLLM 保持同样的四段式：create_weights 决定参数形态，
    加载器只负责写数据，process_weights_after_loading 做量化或重排，
    apply 才是真正的执行路径。
    """

    name: str | None = None
    bits: int = 16

    def create_weights(self, layer: nn.Module) -> None:
        return

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return

    def apply(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class UnquantizedMethod(QuantizeMethodBase):
    name = None
    bits = 16

    def apply(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, layer.weight, layer.bias)


def iter_quantized_modules(model: nn.Module):
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if method is not None and getattr(method, "name", None) is not None:
            yield module


def method_histogram(model: nn.Module) -> dict[str, int]:
    counts: dict[str, int] = {}
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if method is None:
            continue
        key = getattr(method, "name", None) or "fp16"
        counts[key] = counts.get(key, 0) + 1
    return counts
