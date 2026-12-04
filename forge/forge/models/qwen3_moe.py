from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3MoeConfig

from forge.layers.embed_head import LMHead, VocabEmbedding
from forge.layers.layernorm import RMSNorm
from forge.layers.linear import Linear
from forge.layers.rotary_embedding import resolve_rope_config
from forge.models.qwen3 import Qwen3Attention, Qwen3MLP


class _StackedWeight(nn.Module):
    def __init__(self, *shape: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))


class Qwen3MoeExperts(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.intermediate = config.moe_intermediate_size
        hidden = config.hidden_size
        self.gate_up_proj = _StackedWeight(self.num_experts, 2 * self.intermediate, hidden)
        self.down_proj = _StackedWeight(self.num_experts, hidden, self.intermediate)
        self.gate_up_proj.weight.weight_loader = self._load_gate_up
        self.down_proj.weight.weight_loader = self._load_down

    def _load_gate_up(self, param, loaded, shard_id) -> None:
        if shard_id is None:

            param.data.copy_(loaded)
            return
        expert, shard = shard_id
        offset = 0 if shard == 0 else self.intermediate
        param.data[expert, offset : offset + self.intermediate].copy_(loaded)

    def _load_down(self, param, loaded, expert=None) -> None:
        if expert is None:
            param.data.copy_(loaded)
        else:
            param.data[expert].copy_(loaded)

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor):
        gate_up_weight = self.gate_up_proj.weight
        down_weight = self.down_proj.weight
        out = torch.zeros_like(x)
        for expert in torch.unique(expert_ids).tolist():
            rows, slots = torch.where(expert_ids == expert)
            if rows.numel() == 0:
                continue
            hidden = x.index_select(0, rows)
            gate_up = F.linear(hidden, gate_up_weight[expert])
            gate, up = gate_up.chunk(2, dim=-1)
            hidden = (F.silu(gate) * up) @ down_weight[expert].t()
            hidden = hidden * weights[rows, slots].to(x.dtype).unsqueeze(-1)
            out.index_add_(0, rows, hidden)
        return out


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = getattr(config, "norm_topk_prob", False)
        # 路由层刻意用 nn.Linear 而不是本仓库的 Linear：它不是量化目标。
        # 量化 gate 会直接改变 top-k 专家的选择，精度损失远大于省下的那点权重。
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Qwen3MoeExperts(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.gate(x).float(), dim=-1)
        weights, ids = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return self.experts(x, ids, weights)


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        rope_theta, rope_scaling = resolve_rope_config(config)
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            head_dim=getattr(config, "head_dim", None),
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
        )
        sparse_step = getattr(config, "decoder_sparse_step", 1)
        dense_layers = set(getattr(config, "mlp_only_layers", []) or [])
        if layer_idx in dense_layers or (sparse_step and (layer_idx + 1) % sparse_step != 0):
            self.mlp = Qwen3MLP(
                config.hidden_size, config.intermediate_size, config.hidden_act
            )
        else:
            self.mlp = Qwen3MoeSparseMoeBlock(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden, residual):
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(positions, hidden)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


class Qwen3MoeModel(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3MoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, positions):
        hidden = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        hidden, _ = self.norm(hidden, residual)
        return hidden


class Qwen3MoeForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),

        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    expert_modules_mapping = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
        "down_proj": ("down_proj", None),
    }

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.config = config
        self.model = Qwen3MoeModel(config)
        self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)
