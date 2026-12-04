from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from forge.layers.linear import Linear, MergedGateUpLinear, QKVLinear
from forge.quantization.checkpoint import (
    describe_manifest,
    export_quant_checkpoint,
    load_quant_state,
    read_manifest,
)
from forge.quantization.config import MixedQuantConfig
from forge.quantization.formats import (
    dequantize_weight,
    pack_int4,
    quantize_weight,
    unpack_int4,
)
from forge.quantization.methods import finalize_quantization


class FormatTest(unittest.TestCase):
    def test_pack_int4_roundtrip(self):
        torch.manual_seed(0)
        q = torch.randint(-8, 8, (7, 64), dtype=torch.int8)
        packed = pack_int4(q)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (7, 32))
        self.assertTrue(torch.equal(unpack_int4(packed, 64), q))

    def test_pack_int4_rejects_odd_k(self):
        with self.assertRaises(ValueError):
            pack_int4(torch.zeros(2, 5, dtype=torch.int8))

    def test_int4_group_error_bound(self):
        torch.manual_seed(1)
        weight = torch.randn(32, 256)
        quant = quantize_weight(weight, 4, 128)
        restored = dequantize_weight(quant.qweight, quant.scales, 4, 128, 256)
        absmax = weight.abs().view(32, 2, 128).amax(dim=2).clamp(min=1e-8)
        error = (restored - weight).abs().view(32, 2, 128).amax(dim=2)
        self.assertTrue(torch.all(error <= absmax / 14 + 1e-5))

    def test_int8_per_channel_matches_previous_formula(self):
        torch.manual_seed(2)
        weight = torch.randn(16, 64)
        quant = quantize_weight(weight, 8, -1)
        scale = weight.abs().amax(dim=1).clamp(min=1e-8) / 127
        expected = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        self.assertTrue(torch.equal(quant.qweight, expected))
        torch.testing.assert_close(quant.scales.squeeze(1), scale)

    def test_group_size_must_divide_k(self):
        with self.assertRaises(ValueError):
            quantize_weight(torch.randn(4, 100), 4, 128)


class ConfigTest(unittest.TestCase):
    def test_uniform(self):
        spec = MixedQuantConfig.uniform("w4a16", 64)
        self.assertEqual(spec.spec_for("anything"), ("w4a16", 64))

    def test_rules_and_override(self):
        spec = MixedQuantConfig.from_spec(
            {
                "default": "fp16",
                "group_size": 128,
                "rules": [
                    {"match": "model.layers.*.mlp.*", "method": "w4a16", "group_size": 64},
                    {"match": "model.layers.*.self_attn.qkv_proj", "method": "w8a16"},
                ],
                "layer_overrides": {"model.layers.0.mlp.down_proj": "fp16"},
            }
        )
        self.assertEqual(spec.spec_for("model.layers.3.mlp.gate_up_proj"), ("w4a16", 64))
        self.assertEqual(spec.spec_for("model.layers.3.self_attn.qkv_proj"), ("w8a16", 128))
        self.assertEqual(spec.spec_for("model.layers.0.mlp.down_proj"), (None, 128))
        self.assertEqual(spec.spec_for("model.embed_tokens"), (None, 128))

    def test_from_file_and_roundtrip(self):
        payload = {
            "default": "w8a16",
            "group_size": 128,
            "rules": [{"match": "*.mlp.*", "method": "w4a16"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quant.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            spec = MixedQuantConfig.from_file(path)
        self.assertEqual(spec.to_dict()["default"], "w8a16")
        self.assertEqual(spec.spec_for("x.mlp.y"), ("w4a16", 128))

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            MixedQuantConfig.uniform("int2")


def make_model(dtype=torch.float32) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Module()
    model.qkv = QKVLinear(64, 16, 4, 2)
    model.gate_up = MergedGateUpLinear(64, 128)
    model.o_proj = Linear(64, 64)
    for param in model.parameters():
        param.data.normal_(0, 0.05)
    return model.to(dtype)


class LifecycleTest(unittest.TestCase):
    def test_mixed_precision_assignment(self):
        model = make_model()
        spec = MixedQuantConfig.from_spec(
            {
                "default": "w4a16",
                "layer_overrides": {"o_proj": "fp16"},
            }
        )
        counts = spec.assign(model)
        self.assertEqual(counts["w4a16"], 2)
        self.assertEqual(counts["fp16"], 1)
        hist = finalize_quantization(model)
        self.assertEqual(hist["w4a16"], 2)
        self.assertIsNone(model.qkv.weight)
        self.assertEqual(model.qkv.qweight.dtype, torch.uint8)
        self.assertEqual(model.qkv.qweight.shape, (128, 32))
        self.assertIsNotNone(model.o_proj.weight)

    def test_export_load_roundtrip(self):
        spec = MixedQuantConfig.from_spec({"default": "w4a16", "group_size": 64})
        source = make_model()
        spec.assign(source)
        finalize_quantization(source)

        with tempfile.TemporaryDirectory() as tmp:
            export_quant_checkpoint(source, tmp, spec, metadata={"source_model": "tiny"})
            manifest = read_manifest(tmp)
            self.assertEqual(len(manifest["layers"]), 3)
            self.assertIn("w4a16", describe_manifest(tmp))

            target = make_model(dtype=torch.float16)
            spec.assign(target, pre_quantized=True)
            load_quant_state(target, tmp)
            for name in ("qkv", "gate_up", "o_proj"):
                self.assertTrue(
                    torch.equal(getattr(source, name).qweight, getattr(target, name).qweight),
                    f"{name} qweight 不一致",
                )
                self.assertTrue(
                    torch.equal(
                        getattr(source, name).weight_scale,
                        getattr(target, name).weight_scale,
                    ),
                    f"{name} scale 不一致",
                )

    def test_quantized_linear_forward_runs_on_cpu(self):
        spec = MixedQuantConfig.uniform("w4a16", 64)
        model = make_model()
        spec.assign(model)
        finalize_quantization(model)
        x = torch.randn(3, 64)
        out = model.o_proj(x)
        self.assertEqual(out.shape, (3, 64))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
