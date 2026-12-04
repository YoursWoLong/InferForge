from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from forge.quantization.config import MixedQuantConfig
from forge.quantization.formats import read_json, write_json

MANIFEST_NAME = "quant_config.json"
STATE_NAME = "quant_state.safetensors"
FORMAT_NAME = "inferforge-quant"
FORMAT_VERSION = 1


def iter_quant_layers(model):
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None or getattr(method, "name", None) is None:
            continue
        if not hasattr(module, "qweight"):
            continue
        yield name, module


def build_manifest(model, spec: MixedQuantConfig, metadata: dict | None = None) -> dict:
    layers = {}
    for name, module in iter_quant_layers(model):
        k = module.qweight.shape[-1] * (2 if module.qweight.dtype == torch.uint8 else 1)
        layers[name] = {
            "method": module.quant_method.name,
            "bits": 4 if module.qweight.dtype == torch.uint8 else 8,
            "group_size": int(module.quant_group_size),
            "shape": [int(module.qweight.shape[0]), int(k)],
        }
    manifest = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": spec.to_dict(),
        "layers": layers,
    }
    if metadata:
        manifest["metadata"] = metadata
    return manifest


def export_quant_checkpoint(
    model,
    output_dir: str | Path,
    spec: MixedQuantConfig,
    metadata: dict | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, module in iter_quant_layers(model):
        tensors[f"{name}.qweight"] = module.qweight.detach().to("cpu").contiguous()
        tensors[f"{name}.weight_scale"] = (
            module.weight_scale.detach().float().to("cpu").contiguous()
        )
    if not tensors:
        raise RuntimeError("模型里没有量化层，无法导出量化 checkpoint")
    save_file(tensors, str(output_dir / STATE_NAME))
    write_json(output_dir / MANIFEST_NAME, build_manifest(model, spec, metadata))
    return output_dir


def read_manifest(path: str | Path) -> dict:
    path = Path(path)
    manifest_path = path / MANIFEST_NAME if path.is_dir() else path
    manifest = read_json(manifest_path)
    if manifest.get("format") != FORMAT_NAME:
        raise ValueError(f"{manifest_path} 不是 InferForge 量化 checkpoint")
    if int(manifest.get("version", 0)) != FORMAT_VERSION:
        raise ValueError(f"不支持的量化 checkpoint 版本: {manifest.get('version')}")
    return manifest


def checkpoint_config(path: str | Path) -> MixedQuantConfig:
    return MixedQuantConfig.from_spec(read_manifest(path)["config"])


def load_quant_state(model, path: str | Path) -> dict:
    path = Path(path)
    manifest = read_manifest(path)
    state = load_file(str(path / STATE_NAME), device="cpu")
    layers = manifest.get("layers", {})
    loaded = 0
    for name, module in iter_quant_layers(model):
        entry = layers.get(name)
        if entry is None:
            raise RuntimeError(f"checkpoint 缺少量化层 {name}")
        qkey, skey = f"{name}.qweight", f"{name}.weight_scale"
        if qkey not in state or skey not in state:
            raise RuntimeError(f"checkpoint 缺少 {qkey} 或 {skey}")
        qweight = state[qkey].to(module.qweight.device)
        scales = state[skey].to(module.weight_scale.device)
        if tuple(qweight.shape) != tuple(module.qweight.shape):
            raise RuntimeError(
                f"{name} qweight 形状不匹配: checkpoint {tuple(qweight.shape)} "
                f"vs 模型 {tuple(module.qweight.shape)}"
            )
        module.qweight.copy_(qweight)
        module.weight_scale.copy_(scales)
        loaded += 1
    if loaded != len(layers):
        raise RuntimeError(
            f"checkpoint 记录了 {len(layers)} 个量化层，模型只匹配 {loaded} 个；"
            "请确认模型结构与量化配置一致"
        )
    return manifest


def describe_manifest(path: str | Path) -> str:
    manifest = read_manifest(path)
    layers = manifest.get("layers", {})
    counts: dict[str, int] = {}
    for entry in layers.values():
        key = f"{entry['method']}(g={entry['group_size']})"
        counts[key] = counts.get(key, 0) + 1
    detail = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items()))
    return f"{len(layers)} 个量化层 | {detail or '空'}"
