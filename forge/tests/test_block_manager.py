from __future__ import annotations

import unittest

from forge.engine.block_manager import BlockManager
from forge.engine.sequence import Sequence
from forge.sampling_params import SamplingParams


class TestBlockManager(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def _full_blocks(self, n_blocks: int) -> list[int]:
        return list(range(n_blocks * Sequence.block_size))

    def test_prefix_caching_hit(self):
        bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=True)
        prompt = self._full_blocks(3)
        seq1 = Sequence(prompt, SamplingParams(max_tokens=1))
        n1 = bm.can_allocate(seq1)
        self.assertEqual(n1, 0)
        bm.allocate(seq1, n1)

        seq1.num_scheduled_tokens = seq1.num_tokens
        bm.hash_blocks(seq1)
        seq1.num_cached_tokens = seq1.num_tokens
        bm.deallocate(seq1)

        seq2 = Sequence(prompt + [99], SamplingParams(max_tokens=1))
        n2 = bm.can_allocate(seq2)
        self.assertGreaterEqual(n2, 2)

    def test_prefix_caching_disabled(self):
        bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=False)
        prompt = self._full_blocks(3)
        seq1 = Sequence(prompt, SamplingParams(max_tokens=1))
        bm.allocate(seq1, bm.can_allocate(seq1))
        seq1.num_scheduled_tokens = seq1.num_tokens
        bm.hash_blocks(seq1)
        bm.deallocate(seq1)

        seq2 = Sequence(prompt, SamplingParams(max_tokens=1))
        self.assertEqual(bm.can_allocate(seq2), 0)


if __name__ == "__main__":
    unittest.main()
