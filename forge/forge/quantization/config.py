from __future__ import annotations

import json
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from forge.quantization.base import QuantizeMethodBase, UnquantizedMethod, method_histogram
from forge.quantization.formats import DEFAULT_GROUP_SIZE
from forge.quantization.methods import build_method

VALID_METHODS = (None, "fp16", "w8a16", "w8a8", "w4a16")


@dataclass
class QuantRule:
    match: str
    method: str | None
    group_size: int = DEFAULT_GROUP_SIZE

    @classmethod
    def from_dict(cls, data: dict) -> "QuantRule":
        if "match" not in data:
            raise ValueError("量化规则缺少 match 字段")
        return cls(
            match=str(data["match"]),
            method=_normalize_method(data.get("method")),
            group_size=int(data.get("group_size", DEFAULT_GROUP_SIZE)),
        )


def _normalize_method(name) -> str | None:
    if name is None:
        return None
    text = str(name).strip().lower()
    if text in ("", "none", "fp16", "float16", "unquantized"):
        return None
    if text not in ("w8a16", "w8a8", "w4a16"):
        raise ValueError(f"不支持的量化方法: {name}，可选 fp16 / w8a16 / w8a8 / w4a16")
    return text


@dataclass
class MixedQuantConfig:
    """逐模块混合精度配置。

    default 决定未命中规则的模块，rules 按顺序匹配模块全名（fnmatch 语义，
    * 可以跨越 . 层级）。分配器只需要产出 rules 或 layer_overrides，
    框架负责把名字解析成具体量化方法。
    """

    default: str | None = None
    group_size: int = DEFAULT_GROUP_SIZE
    rules: list[QuantRule] = field(default_factory=list)
    layer_overrides: dict[str, str | None] = field(default_factory=dict)
    _methods: dict = field(default_factory=dict, repr=False)

    @classmethod
    def uniform(cls, method: str | None, group_size: int = DEFAULT_GROUP_SIZE):
        return cls(default=_normalize_method(method), group_size=group_size)

    @classmethod
    def from_spec(cls, spec) -> "MixedQuantConfig | None":
        """接受 None / 方法名字符串 / dict / 配置文件路径。"""
        if spec is None:
            return None
        if isinstance(spec, MixedQuantConfig):
            return spec
        if isinstance(spec, str):
            path = Path(spec)
            if path.exists():
                return cls.from_file(path)
            return cls.uniform(spec)
        if not isinstance(spec, dict):
            raise ValueError(f"无法解析量化配置: {type(spec).__name__}")

        rules = [QuantRule.from_dict(item) for item in spec.get("rules", [])]
        overrides = {
            str(name): _normalize_method(value)
            for name, value in (spec.get("layer_overrides") or {}).items()
        }
        return cls(
            default=_normalize_method(spec.get("default")),
            group_size=int(spec.get("group_size", DEFAULT_GROUP_SIZE)),
            rules=rules,
            layer_overrides=overrides,
        )

    @classmethod
    def from_file(cls, path: Path) -> "MixedQuantConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    f"读取 {path.name} 需要 pyyaml，或改用 JSON 配置"
                ) from exc
            spec = yaml.safe_load(text)
        else:
            spec = json.loads(text)
        return cls.from_spec(spec)

    def spec_for(self, prefix: str) -> tuple[str | None, int]:
        if prefix in self.layer_overrides:
            return self.layer_overrides[prefix], self.group_size
        for rule in self.rules:
            if fnmatch(prefix, rule.match):
                return rule.method, rule.group_size
        return self.default, self.group_size

    def get_quant_method(
        self, prefix: str, layer=None, pre_quantized: bool = False
    ) -> QuantizeMethodBase:
        method_name, group_size = self.spec_for(prefix)
        if layer is not None:
            layer._pre_quantized = pre_quantized
        if method_name is None:
            return UnquantizedMethod()
        key = (method_name, group_size)
        if key not in self._methods:
            self._methods[key] = build_method(method_name, group_size)
        return self._methods[key]

    def assign(self, model, pre_quantized: bool = False) -> dict[str, int]:
        from forge.layers.linear import Linear, MergedGateUpLinear, QKVLinear

        target = (Linear, QKVLinear, MergedGateUpLinear)
        for name, module in model.named_modules():
            if not isinstance(module, target):
                continue
            method = self.get_quant_method(name, module, pre_quantized)
            module.prefix = name
            module.quant_method = method
        counts = method_histogram(model)
        for module in model.modules():
            if isinstance(module, target):
                module.quant_method.create_weights(module)
        return counts

    def describe(self) -> str:
        if self.default is None and not self.rules and not self.layer_overrides:
            return "fp16"
        if not self.rules and not self.layer_overrides:
            return f"uniform:{self.default}"
        return f"mixed({self.default}, rules={len(self.rules)}, overrides={len(self.layer_overrides)})"

    def to_dict(self) -> dict:
        return {
            "default": self.default,
            "group_size": self.group_size,
            "rules": [
                {"match": r.match, "method": r.method, "group_size": r.group_size}
                for r in self.rules
            ],
            "layer_overrides": dict(self.layer_overrides),
        }


def resolve_quant_config(config) -> MixedQuantConfig | None:
    """把 Config 上的 quantization / quant_config 归一到同一个对象。"""
    quant = getattr(config, "quant_config", None)
    if quant is not None:
        return MixedQuantConfig.from_spec(quant)
    legacy = getattr(config, "quantization", None)
    if legacy:
        return MixedQuantConfig.uniform(legacy)
    return None
