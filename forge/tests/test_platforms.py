from __future__ import annotations

import unittest

from forge.platforms import DeviceProfile


def desktop_4090() -> DeviceProfile:
    return DeviceProfile(
        name="NVIDIA GeForce RTX 4090",
        capability=(8, 9),
        total_memory=24 * 1024**3,
        sm_count=128,
        integrated_memory=False,
    )


def jetson_orin_nano() -> DeviceProfile:
    return DeviceProfile(
        name="Orin",
        capability=(8, 7),
        total_memory=int(7.4 * 1024**3),
        sm_count=8,
        integrated_memory=True,
    )


class DeviceProfileTest(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(desktop_4090().sm_tag, "sm_89")
        self.assertEqual(jetson_orin_nano().arch, "8.7")

    def test_capability_flags(self):
        desktop = desktop_4090()
        edge = jetson_orin_nano()
        self.assertTrue(desktop.supports_bf16)
        self.assertTrue(desktop.supports_fp8)
        self.assertTrue(edge.supports_bf16)
        self.assertFalse(edge.supports_fp8)
        self.assertFalse(desktop.is_edge)
        self.assertTrue(edge.is_edge)

    def test_dtype_resolution(self):
        self.assertEqual(desktop_4090().resolve_dtype("auto"), "bfloat16")
        self.assertEqual(jetson_orin_nano().resolve_dtype("fp16"), "float16")
        old = DeviceProfile("GTX 1060", (6, 1), 5 * 1024**3, 10, False)
        self.assertEqual(old.resolve_dtype("auto"), "float16")
        with self.assertRaises(ValueError):
            old.resolve_dtype("bf16")

    def test_runtime_defaults_differ_by_form_factor(self):
        desktop = desktop_4090().recommend_runtime()
        edge = jetson_orin_nano().recommend_runtime()
        self.assertGreater(desktop["max_num_seqs"], edge["max_num_seqs"])
        self.assertGreaterEqual(edge["memory_reserve_mb"], 2048)
        self.assertLessEqual(edge["max_model_len"], 4096)

    def test_serialization(self):
        data = jetson_orin_nano().to_dict()
        self.assertEqual(data["sm"], "sm_87")
        self.assertTrue(data["integrated_memory"])


if __name__ == "__main__":
    unittest.main()
