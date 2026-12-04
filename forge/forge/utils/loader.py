from __future__ import annotations

import os
from glob import glob

import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param, loaded_weight: torch.Tensor, shard_id=None) -> None:
    param.data.copy_(loaded_weight)


def _load_into(model: nn.Module, target: str) -> nn.Parameter | torch.Tensor | None:
    """按名字取参数或 buffer；量化层在预量化路径下 weight 为 None。"""
    try:
        return model.get_parameter(target)
    except AttributeError:
        pass
    try:
        return model.get_buffer(target)
    except AttributeError:
        return None


def load_weights(model: nn.Module, path: str, skip_missing: bool = False) -> int:
    """加载 safetensors 权重。

    skip_missing=True 用于预量化 checkpoint：量化层已经没有浮点 weight，
    对应张量应当跳过而不是报错；其余张量必须全部命中。
    """
    if not os.path.isdir(path):
        raise ValueError(f"权重目录不存在: {path}")

    packed = getattr(model, "packed_modules_mapping", {})
    expert_packed = getattr(model, "expert_modules_mapping", {})

    stacked_names = {fused for fused, _ in expert_packed.values()}
    loaded = 0
    skipped = 0
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, framework="pt", device="cpu") as f:
            for weight_name in f.keys():
                source_name = weight_name
                if hasattr(model, "map_weight_name"):
                    weight_name = model.map_weight_name(weight_name)
                module_path, _, param_name = weight_name.rpartition(".")
                parent, _, leaf = module_path.rpartition(".")
                container, _, maybe_expert = parent.rpartition(".")
                tensor = f.get_tensor(source_name)

                target = weight_name
                shard = None
                if leaf == "experts" and param_name in stacked_names:
                    target = f"{module_path}.{param_name}.weight"
                elif maybe_expert.isdigit() and leaf in expert_packed:
                    fused_leaf, fused_shard = expert_packed[leaf]
                    target = f"{container}.{fused_leaf}.{param_name}"
                    shard = int(maybe_expert) if fused_shard is None else (
                        int(maybe_expert),
                        fused_shard,
                    )
                elif leaf in packed and hasattr(model.get_submodule(parent), packed[leaf][0]):
                    fused_leaf, fused_shard = packed[leaf]
                    prefix = parent if not maybe_expert.isdigit() else container
                    target = f"{prefix}.{fused_leaf}.{param_name}"
                    shard = fused_shard

                param = _load_into(model, target)
                if param is None:
                    if skip_missing:
                        skipped += 1
                        continue
                    raise KeyError(f"模型里没有参数 {target}（来自 {source_name}）")

                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, tensor, shard)
                loaded += 1

    if loaded == 0:
        raise RuntimeError(f"{path} 下没有找到可加载的 safetensors 权重")
    message = f"[forge] loaded {loaded} tensors from {path}"
    if skipped:
        message += f" (skipped {skipped} quantized tensors)"
    print(message, flush=True)
    return loaded
