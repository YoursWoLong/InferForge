from __future__ import annotations

import tempfile
import unittest

import torch
from safetensors.torch import save_file

from forge.models import qwen3, qwen3_moe
from forge.models.registry import build_model
from forge.utils.loader import load_weights
from tests.test_hf_parity import tiny_config


def moe_tiny():
    return tiny_config("qwen3_moe")


class StackedExpertTest(unittest.TestCase):
    def setUp(self):
        self.config = moe_tiny()
        self.model = build_model(self.config)
        torch.manual_seed(0)
        for param in self.model.parameters():
            param.data.normal_(0, 0.02)

    def _stacked_checkpoint(self) -> dict[str, torch.Tensor]:
        experts = self.model.model.layers[0].mlp.experts
        weight = experts.gate_up_proj.weight
        return {
            "model.layers.0.mlp.experts.gate_up_proj": weight.detach().clone(),
            "model.layers.0.mlp.experts.down_proj": experts.down_proj.weight.detach().clone(),
        }

    def test_stacked_tensors_fill_the_same_parameters(self):
        expected_gate_up = self.model.model.layers[0].mlp.experts.gate_up_proj.weight.clone()
        expected_down = self.model.model.layers[0].mlp.experts.down_proj.weight.clone()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            save_file(self._stacked_checkpoint(), f"{directory}/model.safetensors")
            fresh = build_model(self.config)
            load_weights(fresh, directory)

        experts = fresh.model.layers[0].mlp.experts
        torch.testing.assert_close(experts.gate_up_proj.weight, expected_gate_up)
        torch.testing.assert_close(experts.down_proj.weight, expected_down)


if __name__ == "__main__":
    unittest.main()
