from __future__ import annotations

import tempfile
import unittest

import torch
from safetensors.torch import save_file
from transformers import (
    AutoConfig,
    LlamaForCausalLM,
    Qwen3ForCausalLM,
    Qwen3MoeForCausalLM,
)

from forge.config import Config
from forge.engine.batch import BatchBuffers
from forge.engine.sequence import Sequence
from forge.models.registry import build_model
from forge.utils.context import reset_context, set_context


def checkpoint_from(model, convert) -> dict[str, torch.Tensor]:
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    state.pop("lm_head.weight", None)
    return convert(state)


def split_fused(state, hf) -> dict[str, torch.Tensor]:
    heads = hf.num_attention_heads
    kv_heads = hf.num_key_value_heads
    head_dim = getattr(hf, "head_dim", hf.hidden_size // heads)
    q_size = heads * head_dim
    kv_size = kv_heads * head_dim
    out = {}
    for key, value in state.items():
        if key.endswith("self_attn.qkv_proj.weight"):
            prefix = key[: -len("qkv_proj.weight")]
            out[prefix + "q_proj.weight"] = value[:q_size]
            out[prefix + "k_proj.weight"] = value[q_size : q_size + kv_size]
            out[prefix + "v_proj.weight"] = value[q_size + kv_size :]
        elif key.endswith("mlp.experts.gate_up_proj") or key.endswith(
            "mlp.experts.gate_up_proj.weight"
        ):

            prefix = key.rpartition("experts.gate_up_proj")[0]
            half = value.shape[1] // 2
            for expert in range(value.shape[0]):
                out[f"{prefix}experts.{expert}.gate_proj.weight"] = value[expert, :half]
                out[f"{prefix}experts.{expert}.up_proj.weight"] = value[expert, half:]
        elif key.endswith("mlp.experts.down_proj") or key.endswith(
            "mlp.experts.down_proj.weight"
        ):
            prefix = key.rpartition("experts.down_proj")[0]
            for expert in range(value.shape[0]):
                out[f"{prefix}experts.{expert}.down_proj.weight"] = value[expert]
        elif key.endswith("mlp.gate_up_proj.weight"):
            prefix = key[: -len("gate_up_proj.weight")]
            half = value.shape[0] // 2
            out[prefix + "gate_proj.weight"] = value[:half]
            out[prefix + "up_proj.weight"] = value[half:]
        else:
            out[key] = value
    return out


def tiny_config(kind: str):
    common = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    # rope_theta 刻意不用 10000：transformers 5.x 把 rope_theta 收进了
    # rope_parameters，若代码只会 getattr(config, "rope_theta") 就会静默退回
    # 10000 默认值——用非默认值才能真正覆盖这条分支。
    if kind == "qwen3":
        return AutoConfig.for_model(
            "qwen3", head_dim=16, rope_theta=500000.0, **common
        )
    if kind == "qwen3_moe":
        return AutoConfig.for_model(
            "qwen3_moe",
            head_dim=16,
            rope_theta=500000.0,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            norm_topk_prob=True,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            **common,
        )
    return AutoConfig.for_model("llama", rope_theta=1000000.0, **common)


class HfParityTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_logits_match_huggingface(self):
        for kind, hf_class in (
            ("qwen3", Qwen3ForCausalLM),
            ("llama", LlamaForCausalLM),
            ("qwen3_moe", Qwen3MoeForCausalLM),
        ):
            with self.subTest(model=kind), tempfile.TemporaryDirectory(
                ignore_cleanup_errors=True
            ) as directory:
                hf = tiny_config(kind)
                hf._attn_implementation = "eager"
                hf.save_pretrained(directory)
                reference = hf_class(hf).float().cuda().eval()
                save_file(
                    checkpoint_from(reference, lambda s: split_fused(s, hf)),
                    f"{directory}/model.safetensors",
                )

                config = Config(
                    directory,
                    dtype="float32",
                    max_model_len=128,
                    max_num_batched_tokens=64,
                    max_num_seqs=2,
                    block_size=16,
                    enable_prefix_caching=False,
                    enable_cuda_graphs=False,
                    gpu_memory_utilization=0.30,
                )
                model = build_model(hf)
                from forge.utils.loader import load_weights

                load_weights(model, directory)
                model.cuda().eval()

                Sequence.block_size = config.block_size
                seq = Sequence([1, 5, 9, 11, 20, 33, 41, 7])
                seq.num_scheduled_tokens = len(seq)
                buffers = BatchBuffers(8, 1, 128, config.block_size, torch.device("cuda"))
                batch = buffers.prepare_prefill([seq])

                with torch.inference_mode():
                    set_context(True, batch)
                    try:
                        hidden = model(batch.input_ids, batch.positions)
                        actual = model.compute_logits(hidden)
                    finally:
                        reset_context()
                    expected = reference(
                        input_ids=batch.input_ids[None],
                        position_ids=batch.positions[None],
                    ).logits[0]

                torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


if __name__ == "__main__":
    unittest.main()
