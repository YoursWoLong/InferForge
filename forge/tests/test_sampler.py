from __future__ import annotations

import unittest

import torch

from forge.layers.sampler import Sampler


class TestSampler(unittest.TestCase):
    def setUp(self):
        self.sampler = Sampler()
        torch.manual_seed(0)

    def test_greedy(self):
        logits = torch.tensor([[1.0, 5.0, 2.0], [9.0, 1.0, 0.0]])
        temps = torch.zeros(2)
        out = self.sampler(logits, temps)
        self.assertEqual(out.tolist(), [1, 0])

    def test_top_k_masks_others(self):
        logits = torch.tensor([[0.0, 10.0, 9.0, -5.0]])
        temps = torch.tensor([1.0])
        top_ks = torch.tensor([1], dtype=torch.int32)

        outs = [int(self.sampler(logits, temps, top_ks=top_ks).item()) for _ in range(20)]
        self.assertTrue(all(x == 1 for x in outs))

    def test_repetition_penalty(self):
        logits = torch.tensor([[3.0, 2.0, 1.0]])
        temps = torch.zeros(1)
        penalties = torch.tensor([2.0])

        out = self.sampler(
            logits.clone(),
            temps,
            repetition_penalties=penalties,
            token_ids=[[0]],
        )
        self.assertEqual(int(out.item()), 1)

    def test_seed_reproducible(self):
        logits = torch.randn(1, 50)
        temps = torch.tensor([1.0])
        a = self.sampler(logits, temps, seeds=[123]).item()
        b = self.sampler(logits, temps, seeds=[123]).item()
        c = self.sampler(logits, temps, seeds=[456]).item()
        self.assertEqual(a, b)

        _ = c


if __name__ == "__main__":
    unittest.main()
