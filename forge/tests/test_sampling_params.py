from __future__ import annotations

import unittest

from forge.sampling_params import SamplingParams


class TestSamplingParams(unittest.TestCase):
    def test_defaults(self):
        sp = SamplingParams()
        self.assertEqual(sp.temperature, 0.0)
        self.assertEqual(sp.top_k, 0)
        self.assertEqual(sp.top_p, 1.0)
        self.assertEqual(sp.repetition_penalty, 1.0)
        self.assertIsNone(sp.seed)
        self.assertEqual(sp.stop, [])
        self.assertEqual(sp.stop_token_ids, [])

    def test_stop_str_coerced_to_list(self):
        sp = SamplingParams(stop="END")
        self.assertEqual(sp.stop, ["END"])

    def test_invalid_top_p(self):
        with self.assertRaises(ValueError):
            SamplingParams(top_p=0.0)

    def test_invalid_temperature(self):
        with self.assertRaises(ValueError):
            SamplingParams(temperature=-0.1)


if __name__ == "__main__":
    unittest.main()
