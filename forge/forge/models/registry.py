from __future__ import annotations

import torch.nn as nn

from forge.models.llama import LlamaForCausalLM
from forge.models.qwen3 import Qwen3ForCausalLM
from forge.models.qwen3_moe import Qwen3MoeForCausalLM
from forge.models.qwen_vl import QwenVLForConditionalGeneration


_MODEL_TYPES = {
    "qwen3": Qwen3ForCausalLM,
    "qwen3_moe": Qwen3MoeForCausalLM,
    "qwen2_vl": QwenVLForConditionalGeneration,
    "qwen2_5_vl": QwenVLForConditionalGeneration,
    "llama": LlamaForCausalLM,
}

_ARCHITECTURES = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "Qwen3MoeForCausalLM": Qwen3MoeForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
}


def resolve_model_class(hf_config) -> type[nn.Module]:
    for name in getattr(hf_config, "architectures", None) or []:
        if name in _ARCHITECTURES:
            return _ARCHITECTURES[name]
    model_type = getattr(hf_config, "model_type", "")
    if model_type in _MODEL_TYPES:
        return _MODEL_TYPES[model_type]
    supported = ", ".join(sorted(set(_MODEL_TYPES) | set(_ARCHITECTURES)))
    raise ValueError(
        f"不支持的模型架构 {model_type or hf_config.architectures}；已支持: {supported}"
    )


def build_model(hf_config) -> nn.Module:
    return resolve_model_class(hf_config)(hf_config)
