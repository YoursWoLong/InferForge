from __future__ import annotations

import tempfile
import unittest

import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from forge import SamplingParams
from forge.config import Config
from forge.engine.model_runner import ModelRunner
from forge.engine.scheduler import Scheduler
from forge.engine.sequence import Sequence
from forge.models.qwen3 import Qwen3ForCausalLM


def to_checkpoint_format(state: dict[str, torch.Tensor], hf) -> dict[str, torch.Tensor]:
    q_size = hf.num_attention_heads * hf.head_dim
    kv_size = hf.num_key_value_heads * hf.head_dim
    out = {}
    for key, value in state.items():
        if key.endswith("self_attn.qkv_proj.weight"):
            prefix = key[: -len("qkv_proj.weight")]
            out[prefix + "q_proj.weight"] = value[:q_size]
            out[prefix + "k_proj.weight"] = value[q_size : q_size + kv_size]
            out[prefix + "v_proj.weight"] = value[q_size + kv_size :]
        elif key.endswith("mlp.gate_up_proj.weight"):
            prefix = key[: -len("gate_up_proj.weight")]
            half = value.shape[0] // 2
            out[prefix + "gate_proj.weight"] = value[:half]
            out[prefix + "up_proj.weight"] = value[half:]
        else:
            out[key] = value
    return out


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class TinyModelRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        hf = AutoConfig.for_model(
            "qwen3",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=512,
            max_position_embeddings=1024,
            rms_norm_eps=1e-6,
            rope_theta=10000,
            tie_word_embeddings=True,
        )
        hf.save_pretrained(cls.temp.name)
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            model = Qwen3ForCausalLM(hf)
            state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
            state.pop("lm_head.weight", None)
            save_file(to_checkpoint_format(state, hf), f"{cls.temp.name}/model.safetensors")
        finally:
            torch.set_default_dtype(previous)

        config = Config(
            cls.temp.name,
            dtype="float16",
            max_model_len=256,
            max_num_batched_tokens=64,
            max_num_seqs=2,
            block_size=16,
            enable_prefix_caching=False,
            enable_cuda_graphs=True,
            cuda_graph_sizes="1,2",
            gpu_memory_utilization=0.50,
        )
        cls.runner = ModelRunner(config)
        cls.scheduler = Scheduler(config)
        Sequence.block_size = config.block_size

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()
        cls.temp.cleanup()
        torch.cuda.empty_cache()

    def test_generate_with_graph_and_padding(self):
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        requests = [Sequence([1, 2, 3], params), Sequence([4, 5], params)]
        for seq in requests:
            self.scheduler.add(seq)
        steps = 0
        while not self.scheduler.is_finished():
            seqs, prefill = self.scheduler.schedule()
            token_ids = self.runner.run(seqs, prefill)
            self.assertEqual(len(token_ids), len(seqs))
            for token_id in token_ids:
                self.assertGreaterEqual(token_id, 0)
                self.assertLess(token_id, 512)
            self.scheduler.postprocess(seqs, token_ids, prefill)
            steps += 1
            self.assertLess(steps, 16)
        self.assertTrue(self.decode_graphs_used())

    @classmethod
    def decode_graphs_used(cls):
        return bool(cls.runner.decode_graphs)


if __name__ == "__main__":
    unittest.main()
