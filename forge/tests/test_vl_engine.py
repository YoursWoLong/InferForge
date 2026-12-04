from __future__ import annotations

import gc
import unittest

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from forge.engine.llm_engine import LLMEngine
from forge.sampling_params import SamplingParams
from tests.test_multimodal import split_vl_weights

QWEN3 = r"D:\download\models\Qwen3-0.6B"
IMAGE_TOKEN = 151655
VISION_START = 151652
VISION_END = 151653


def build_checkpoint(directory: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(QWEN3, use_fast=True)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=len(tokenizer),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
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
        image_token_id=IMAGE_TOKEN,
        video_token_id=151656,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
        tie_word_embeddings=False,
    )
    torch.manual_seed(3)
    model = Qwen2_5_VLForConditionalGeneration(config)
    config.save_pretrained(directory)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(split_vl_weights(state, config), f"{directory}/model.safetensors")
    tokenizer.save_pretrained(directory)

    image_processor = Qwen2VLImageProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 32, "longest_edge": 128},
    )

    image_processor.save_pretrained(directory)


class VisionEngineTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_image_generation(self):
        import tempfile

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            build_checkpoint(directory)

            gc.collect()
            torch.cuda.empty_cache()
            engine = LLMEngine(
                directory,
                dtype="float32",
                max_model_len=128,
                max_num_batched_tokens=128,
                max_num_seqs=2,
                gpu_memory_utilization=0.60,
            )
            self.assertFalse(engine.config.enable_prefix_caching)

            image = Image.new("RGB", (32, 32), (200, 30, 30))
            prompt = (
                f"<|vision_start|><|image_pad|><|vision_end|>描述这张图"
            )
            results = engine.generate(
                [{"prompt": prompt, "multi_modal_data": {"image": image}}],
                SamplingParams(max_tokens=4, temperature=0.0),
                verbose=False,
            )
            tokens = results[0]["token_ids"]
            self.assertEqual(len(tokens), 4)


            text = engine.generate(["你好"], SamplingParams(max_tokens=3, temperature=0.0), verbose=False)
            self.assertEqual(len(text[0]["token_ids"]), 3)
            engine.close()


if __name__ == "__main__":
    unittest.main()
