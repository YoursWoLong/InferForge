from __future__ import annotations

import torch
import torch.nn as nn

from forge.layers.embed_head import LMHead, VocabEmbedding
from forge.models.llama import LlamaDecoderLayer


class QwenVLTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        from forge.layers.layernorm import RMSNorm

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, positions, inputs_embeds=None):
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        hidden, _ = self.norm(hidden, residual)
        return hidden


class QwenVLForConditionalGeneration(nn.Module):
    is_multimodal = True
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config):
        super().__init__()
        self.config = config
        text = config.text_config
        text.attention_bias = True
        text.mrope_interleaved = config.model_type == "qwen2_5_vl"
        self.language_model = QwenVLTextModel(text)
        self.lm_head = LMHead(text.vocab_size, text.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.language_model.embed_tokens.weight

        if config.model_type == "qwen2_5_vl":
            from transformers import Qwen2_5_VisionTransformerPretrainedModel

            self.visual = Qwen2_5_VisionTransformerPretrainedModel(config.vision_config)
        elif config.model_type == "qwen2_vl":
            from transformers import Qwen2VisionTransformerPretrainedModel

            self.visual = Qwen2VisionTransformerPretrainedModel(config.vision_config)
        else:
            raise ValueError(f"unsupported vision model: {config.model_type}")
        self.visual.config._attn_implementation = "sdpa"

    def map_weight_name(self, name: str) -> str:
        if name.startswith("model.visual."):
            return name[len("model.") :]
        if name.startswith("model.language_model."):
            return name[len("model.") :]
        if name.startswith("model."):
            return "language_model." + name[len("model.") :]
        return name

    def encode_prompt(self, token_ids, positions, multi_modal_inputs) -> torch.Tensor:
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.lm_head.weight.device)
        hidden = self.language_model.embed_tokens(ids)
        if not multi_modal_inputs:
            return hidden

        pixel_values = multi_modal_inputs["pixel_values"].to(
            device=hidden.device, dtype=hidden.dtype
        )
        grid = multi_modal_inputs["image_grid_thw"].to(hidden.device)
        image_embeds = self.visual(pixel_values, grid)
        if hasattr(image_embeds, "pooler_output"):
            image_embeds = image_embeds.pooler_output
        elif isinstance(image_embeds, tuple):
            image_embeds = image_embeds[0]
        mask = ids == self.config.image_token_id
        if int(mask.sum()) != image_embeds.shape[0]:
            raise ValueError(
                f"图像 token 数({int(mask.sum())})与视觉 embedding 数({image_embeds.shape[0]})不一致"
            )
        hidden[mask] = image_embeds.to(hidden.dtype)
        return hidden

    def forward(self, input_ids, positions, inputs_embeds=None):
        return self.language_model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)
