from __future__ import annotations

import torch
import torch.nn as nn

from forge.layers import ops
from forge.quantization.base import QuantizeMethodBase, method_histogram
from forge.quantization.formats import (
    DEFAULT_GROUP_SIZE,
    dequantize_weight,
    packed_k,
    quantize_weight,
    scale_shape,
)


def normalize_group_size(k: int, group_size: int) -> int:
    """group_size 必须整除 K；不能整除时退化为 per-channel 并提示。"""
    if group_size in (-1, 0, None):
        return -1
    if group_size < 0:
        raise ValueError(f"非法 group_size: {group_size}")
    if k % group_size != 0:
        print(
            f"[forge] K={k} 不能被 group_size={group_size} 整除，"
            f"该层退化为 per-channel 量化",
            flush=True,
        )
        return -1
    return group_size


class _WeightOnlyMethod(QuantizeMethodBase):
    bits = 8
    qweight_dtype = torch.int8

    def __init__(self, group_size: int = -1):
        self.group_size = group_size
        self.group_size_warned = False

    def _effective_group_size(self, k: int) -> int:
        size = normalize_group_size(k, self.group_size)
        if size != self.group_size and not self.group_size_warned:
            self.group_size_warned = True
        return size

    def create_weights(self, layer: nn.Module) -> None:
        """预量化路径下把浮点 weight 换成打包权重，加载时直接写量化数据。

        在线量化路径保持浮点 weight 不变，等权重加载完再转换。
        """
        k = layer.weight.shape[1]
        layer.quant_group_size = self._effective_group_size(k)
        if getattr(layer, "_pre_quantized", False):
            self._allocate_quant_buffers(layer)

    def _allocate_quant_buffers(self, layer: nn.Module) -> None:
        weight = layer.weight
        n, k = weight.shape
        device = weight.device
        layer.register_buffer(
            "qweight",
            torch.empty((n, packed_k(k, self.bits)), dtype=self.qweight_dtype, device=device),
            persistent=False,
        )
        layer.register_buffer(
            "weight_scale",
            torch.empty(
                scale_shape(n, k, layer.quant_group_size),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        # 显式置 None：既释放浮点权重，也让 loader 知道该层没有 fp16 参数
        layer.register_parameter("weight", None)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if layer.weight is None:
            self._check_loaded(layer)
            return
        if hasattr(layer, "qweight"):
            return
        packed = quantize_weight(layer.weight, self.bits, layer.quant_group_size)
        layer.register_buffer("qweight", packed.qweight, persistent=False)
        layer.register_buffer("weight_scale", packed.scales, persistent=False)
        layer.register_parameter("weight", None)

    def _check_loaded(self, layer: nn.Module) -> None:
        if layer.qweight.dtype != self.qweight_dtype:
            raise RuntimeError(
                f"{layer.prefix or 'layer'} 的 qweight dtype 为 {layer.qweight.dtype}，"
                f"但 {self.name} 需要 {self.qweight_dtype}"
            )
        if layer.qweight.shape[0] != layer.weight_scale.shape[0]:
            raise RuntimeError(
                f"{layer.prefix or 'layer'} 量化参数行数不一致: "
                f"qweight {tuple(layer.qweight.shape)} / "
                f"scale {tuple(layer.weight_scale.shape)}"
            )

    def _finish(self, out: torch.Tensor, layer: nn.Module) -> torch.Tensor:
        return out if layer.bias is None else out + layer.bias

    def quantized_bytes(self, layer: nn.Module) -> int:
        total = layer.qweight.numel() * layer.qweight.element_size()
        total += layer.weight_scale.numel() * layer.weight_scale.element_size()
        return total

    def describe(self, layer: nn.Module) -> str:
        n, k = layer.weight_scale.shape[0], layer.qweight.shape[-1] * (2 if self.bits == 4 else 1)
        return f"{self.name}[{n}x{k},g={layer.quant_group_size}]"


class W8A16Method(_WeightOnlyMethod):
    name = "w8a16"
    bits = 8
    qweight_dtype = torch.int8

    def apply(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self._finish(ops.w8a16_gemm(x, layer.qweight, layer.weight_scale), layer)


class W8A8Method(_WeightOnlyMethod):
    name = "w8a8"
    bits = 8
    qweight_dtype = torch.int8

    def apply(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self._finish(ops.w8a8_gemm(x, layer.qweight, layer.weight_scale), layer)


class W4A16Method(_WeightOnlyMethod):
    name = "w4a16"
    bits = 4
    qweight_dtype = torch.uint8

    def __init__(self, group_size: int = DEFAULT_GROUP_SIZE):
        super().__init__(group_size)

    def apply(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self._finish(
            ops.w4a16_gemm(x, layer.qweight, layer.weight_scale, layer.quant_group_size),
            layer,
        )


METHOD_CLASSES = {
    "w8a16": W8A16Method,
    "w8a8": W8A8Method,
    "w4a16": W4A16Method,
}


def build_method(name: str, group_size: int = DEFAULT_GROUP_SIZE) -> QuantizeMethodBase:
    if name not in METHOD_CLASSES:
        raise ValueError(f"不支持的量化方法: {name}，可选 {sorted(METHOD_CLASSES)}")
    return METHOD_CLASSES[name](group_size)


def finalize_quantization(model: nn.Module) -> dict[str, int]:
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if method is None or getattr(method, "name", None) is None:
            continue
        if getattr(module, "_pre_quantized", False) and module.weight is not None:
            raise RuntimeError(
                "预量化 checkpoint 缺少该层的量化权重，不能退回在线量化"
            )
        if module.weight is None and not hasattr(module, "qweight"):
            raise RuntimeError("量化层既没有 weight 也没有 qweight，加载流程有误")
        method.process_weights_after_loading(module)
    return method_histogram(model)


def dequantized_weight(layer: nn.Module, dtype: torch.dtype | None = None) -> torch.Tensor:
    """把某层还原成浮点权重，供对拍和导出使用。"""
    k = layer.qweight.shape[-1] * (2 if layer.qweight.dtype == torch.uint8 else 1)
    return dequantize_weight(
        layer.qweight,
        layer.weight_scale,
        4 if layer.qweight.dtype == torch.uint8 else 8,
        layer.quant_group_size,
        k,
        dtype,
    )
