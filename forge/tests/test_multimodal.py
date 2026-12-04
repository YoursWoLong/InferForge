from __future__ import annotations

import tempfile
import unittest

import torch
from safetensors.torch import save_file
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from forge.config import Config
from forge.engine.batch import BatchBuffers
from forge.engine.sequence import Sequence
from forge.models.registry import build_model
from forge.utils.context import reset_context, set_context
from forge.utils.loader import load_weights
from forge.utils.multimodal import mrope_positions


def split_vl_weights(state, config):
    text = config.text_config
    q_size = text.num_attention_heads * text.head_dim
    kv_size = text.num_key_value_heads * text.head_dim
    out = {}
    for key, value in state.items():
        if "language_model.layers" in key and "self_attn.qkv_proj." in key:
            prefix, suffix = key.rsplit("qkv_proj.", 1)
            names = ("q_proj.", "k_proj.", "v_proj.")
            bounds = (0, q_size, q_size + kv_size, q_size + 2 * kv_size)
            for i, name in enumerate(names):
                out[prefix + name + suffix] = value[bounds[i] : bounds[i + 1]]
        elif "language_model.layers" in key and "mlp.gate_up_proj.weight" in key:
            prefix = key[: -len("gate_up_proj.weight")]
            half = value.shape[0] // 2
            out[prefix + "gate_proj.weight"] = value[:half]
            out[prefix + "up_proj.weight"] = value[half:]
        else:
            out[key] = value
    return out


class MultimodalTest(unittest.TestCase):
    def test_mrope_positions(self):
        config = Qwen2_5_VLConfig(
            vision_config={"spatial_merge_size": 2},
            image_token_id=200,
            video_token_id=201,
        )
        ids = [1, 2, 200, 200, 200, 200, 3, 4]
        positions = mrope_positions(ids, [[1, 4, 4]], config)
        expected = [
            [0, 1, 2, 2, 2, 2, 4, 5],
            [0, 1, 2, 2, 3, 3, 4, 5],
            [0, 1, 2, 3, 2, 3, 4, 5],
        ]
        self.assertEqual(positions.tolist(), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_qwen25_vl_logits(self):
        hf = Qwen2_5_VLConfig(
            text_config=dict(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=512,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                rope_scaling={
                    "type": "mrope",
                    "mrope_section": [2, 3, 3],
                    "mrope_interleaved": True,
                },
                tie_word_embeddings=False,
            ),
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                depth=1,
                num_heads=2,
                out_hidden_size=64,
                patch_size=4,
                temporal_patch_size=2,
                spatial_merge_size=2,
                window_size=8,
                fullatt_block_indexes=[0],
            ),
            image_token_id=200,
            video_token_id=201,
            vision_start_token_id=202,
            vision_end_token_id=203,
            tie_word_embeddings=False,
        )
        torch.manual_seed(11)
        reference = Qwen2_5_VLForConditionalGeneration(hf).float().cuda().eval()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            hf.save_pretrained(directory)
            state = {k: v.detach().cpu().contiguous() for k, v in reference.state_dict().items()}
            save_file(split_vl_weights(state, hf), f"{directory}/model.safetensors")
            config = Config(
                directory,
                dtype="float32",
                max_model_len=128,
                max_num_batched_tokens=64,
                max_num_seqs=2,
                enable_cuda_graphs=False,
                gpu_memory_utilization=0.30,
            )
            model = build_model(config.hf_config)
            load_weights(model, directory)
            model = model.cuda().eval()

            grid = torch.tensor([[1, 8, 8]], dtype=torch.long)
            pixels = torch.randn(64, 3 * 2 * 4 * 4, device="cuda")
            token_ids = [1, 202] + [200] * 16 + [203, 2, 3]
            positions = mrope_positions(token_ids, grid.numpy(), hf)
            seq = Sequence(token_ids)
            seq.num_scheduled_tokens = len(token_ids)
            seq.mrope_positions = positions
            buffers = BatchBuffers(64, 2, 128, 16, torch.device("cuda"), always_mrope=True)
            batch = buffers.prepare_prefill([seq])
            with torch.inference_mode():
                embeds = model.encode_prompt(token_ids, positions, {
                    "pixel_values": pixels,
                    "image_grid_thw": grid,
                })
                set_context(True, batch)
                try:
                    hidden = model(batch.input_ids, batch.positions, embeds)
                finally:
                    reset_context()
                actual = model.compute_logits(hidden[-1:])
            with torch.inference_mode():
                expected = reference(
                    input_ids=batch.input_ids.unsqueeze(0),
                    pixel_values=pixels,
                    image_grid_thw=grid.cuda(),
                ).logits[:, -1]
            torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


if __name__ == "__main__":
    unittest.main()
