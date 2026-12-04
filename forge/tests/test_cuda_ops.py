from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from forge.layers import ops


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class CudaOpsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = ops._ext()
        if not cls.ext:
            raise unittest.SkipTest("CUDA 扩展不可用")
        torch.manual_seed(7)

    def assert_close(self, actual, expected, atol=2e-3, rtol=2e-3):
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)

    def test_add_rms_norm(self):
        x = torch.randn(5, 256, device="cuda", dtype=torch.float16)
        residual = torch.randn_like(x)
        weight = torch.randn(256, device="cuda", dtype=torch.float16)
        summed = x + residual
        variance = summed.float().pow(2).mean(-1, keepdim=True)
        expected = (summed.float() * torch.rsqrt(variance + 1e-6) * weight.float()).half()
        actual, actual_sum = ops.add_rms_norm(x, residual, weight, 1e-6)
        self.assert_close(actual_sum, summed)
        self.assert_close(actual, expected)

    def test_rotary(self):
        tokens, heads_q, heads_k, dim = 7, 4, 2, 64
        positions = torch.randint(0, 32, (tokens,), device="cuda", dtype=torch.long)
        cache = torch.randn(32, dim, device="cuda", dtype=torch.float32)
        q = torch.randn(tokens, heads_q, dim, device="cuda", dtype=torch.float16)
        k = torch.randn(tokens, heads_k, dim, device="cuda", dtype=torch.float16)
        expected_q, expected_k = q.clone(), k.clone()

        def rotate(x):
            half = dim // 2
            cos = cache[positions, :half].unsqueeze(1)
            sin = cache[positions, half:].unsqueeze(1)
            x1, x2 = x[..., :half].float(), x[..., half:].float()
            return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).half()

        ops.rotary_embedding(positions, q, k, cache)
        self.assert_close(q, rotate(expected_q))
        self.assert_close(k, rotate(expected_k))

    def test_reshape_and_cache(self):
        cache = torch.zeros(8, 16, 2, 32, device="cuda", dtype=torch.float16)
        value_cache = torch.zeros_like(cache)
        key = torch.randn(9, 2, 32, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        slots = torch.tensor([0, 1, 15, 16, 31, 40, 63, -1, 79], device="cuda", dtype=torch.int32)
        expected_k, expected_v = cache.clone(), value_cache.clone()
        for i, slot in enumerate(slots.cpu().tolist()):
            if slot >= 0:
                expected_k.view(-1, 2, 32)[slot] = key[i]
                expected_v.view(-1, 2, 32)[slot] = value[i]
        ops.reshape_and_cache(key, value, cache, value_cache, slots)
        self.assert_close(cache, expected_k, atol=0, rtol=0)
        self.assert_close(value_cache, expected_v, atol=0, rtol=0)

    def test_paged_attention(self):
        batch, heads, kv_heads, dim, block_size = 3, 4, 2, 64, 16
        cache = torch.randn(24, block_size, kv_heads, dim, device="cuda", dtype=torch.float16) * 0.2
        value_cache = torch.randn_like(cache) * 0.2
        query = torch.randn(batch, heads, dim, device="cuda", dtype=torch.float16) * 0.2
        lengths = torch.tensor([1, 17, 70], device="cuda", dtype=torch.int32)
        tables = torch.full((batch, 5), -1, device="cuda", dtype=torch.int32)
        tables[0, :1] = torch.tensor([3], device="cuda")
        tables[1, :2] = torch.tensor([5, 6], device="cuda")
        tables[2, :5] = torch.tensor([8, 9, 10, 11, 12], device="cuda")
        scale = dim**-0.5

        expected = []
        for s, length in enumerate(lengths.cpu().tolist()):
            count = (length + block_size - 1) // block_size
            ids = tables[s, :count].long()
            k = cache.index_select(0, ids).reshape(-1, kv_heads, dim)[:length]
            v = value_cache.index_select(0, ids).reshape(-1, kv_heads, dim)[:length]
            k = k.repeat_interleave(heads // kv_heads, dim=1).float()
            v = v.repeat_interleave(heads // kv_heads, dim=1).float()
            scores = torch.einsum("hd,khd->hk", query[s].float(), k) * scale
            probs = torch.softmax(scores, dim=-1)
            expected.append(torch.einsum("hk,khd->hd", probs, v).half())
        expected = torch.stack(expected)
        actual = ops.paged_attention(
            query, cache, value_cache, tables, lengths, block_size, scale, 70
        )
        self.assert_close(actual, expected, atol=8e-3, rtol=8e-3)

    def test_w8a16_gemm(self):
        torch.manual_seed(7)
        weight = torch.randint(-127, 128, (37, 256), device="cuda", dtype=torch.int8)
        scale = torch.full((37,), 0.01, device="cuda", dtype=torch.float32)
        reference_weight = weight.float() * scale[:, None]
        for rows in (1, 5):
            activation = torch.randn(rows, 256, device="cuda", dtype=torch.float16)
            expected = F.linear(activation.float(), reference_weight).half()
            actual = ops.w8a16_gemm(activation, weight, scale)
            self.assert_close(actual, expected, atol=1.2e-2, rtol=1.2e-2)

    def test_w8a8_gemm(self):
        weight = torch.randint(-127, 128, (37, 256), device="cuda", dtype=torch.int8)
        weight_scale = torch.rand(37, device="cuda") * 0.01 + 0.001
        for rows in (1, 5):
            activation = torch.randn(rows, 256, device="cuda", dtype=torch.float16)
            a = activation.float()
            a_scale = a.abs().amax(dim=1).clamp(min=1e-8) / 127
            qa = (a / a_scale[:, None]).round().clamp(-127, 127).to(torch.int32)
            expected = qa.float() @ weight.float().T
            expected = expected.float() * a_scale[:, None] * weight_scale[None, :]
            actual = ops.w8a8_gemm(activation, weight, weight_scale)
            self.assert_close(actual, expected.half(), atol=4e-3, rtol=4e-3)


if __name__ == "__main__":
    unittest.main()
