from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from forge.layers.ops import cuda_ops_available, paged_attention, reshape_and_cache
from forge.utils.context import get_context

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    _HAS_FLASH = True
except ImportError:
    _HAS_FLASH = False

# prefill 与 decode 是两条独立的分支，各有一个可切换的后端：
#   prefill: flash-attn（装了就用） / SDPA fallback
#   decode : 自研 paged kernel（扩展编好就用） / flash-attn / torch fallback
# 默认 auto 表示"各取最快的可用实现"，而不是整体倒向某一个库。
_BACKEND = "auto"


def configure_backend(name: str) -> str:
    global _BACKEND
    if name == "flash" and not _HAS_FLASH:
        raise RuntimeError("指定了 flash attention，但未安装 flash-attn")
    _BACKEND = name
    if name == "auto":
        # 返回值描述的是 decode 实际走的后端：扩展编好就走自研 paged kernel。
        # model_runner 用它判断能否捕获 CUDA Graph，prefill 的 backend 在 _prefill 内部单独判断。
        if cuda_ops_available():
            return "cuda"
        return "flash" if _HAS_FLASH else "cuda"
    return name


class Attention(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, scale: float, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads

        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        if self.k_cache.numel() and ctx.slot_mapping is not None:
            reshape_and_cache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)

        if ctx.is_prefill:
            return self._prefill(q, k, v, ctx)
        return self._decode(q, ctx)

    def _prefill(self, q, k, v, ctx) -> torch.Tensor:
        if _BACKEND == "flash" or (_BACKEND == "auto" and _HAS_FLASH):
            kk, vv = (self.k_cache, self.v_cache) if ctx.block_tables is not None else (k, v)
            return flash_attn_varlen_func(
                q,
                kk,
                vv,
                max_seqlen_q=ctx.max_seqlen_q,
                cu_seqlens_q=ctx.cu_seqlens_q,
                max_seqlen_k=ctx.max_seqlen_k,
                cu_seqlens_k=ctx.cu_seqlens_k,
                softmax_scale=self.scale,
                causal=True,
                block_table=ctx.block_tables,
            )
        return self._prefill_fallback(q, k, v, ctx)

    def _prefill_fallback(self, q, k, v, ctx) -> torch.Tensor:
        cu_q = ctx.cu_seqlens_q.tolist()
        cu_k = ctx.cu_seqlens_k.tolist()
        group = self.num_heads // self.num_kv_heads
        outs = []
        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            ks, ke = cu_k[i], cu_k[i + 1]
            qlen, klen = qe - qs, ke - ks
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)

            if qlen == klen and ctx.block_tables is None:
                ki = k[qs:qe].transpose(0, 1).unsqueeze(0)
                vi = v[qs:qe].transpose(0, 1).unsqueeze(0)
            else:
                block_size = self.k_cache.shape[1]
                num_blocks = (klen + block_size - 1) // block_size
                block_ids = ctx.block_tables[i, :num_blocks].long()
                ki = self.k_cache.index_select(0, block_ids).reshape(
                    -1, self.num_kv_heads, self.head_dim
                )[:klen]
                vi = self.v_cache.index_select(0, block_ids).reshape(
                    -1, self.num_kv_heads, self.head_dim
                )[:klen]
                ki = ki.transpose(0, 1).unsqueeze(0)
                vi = vi.transpose(0, 1).unsqueeze(0)

            if group > 1:
                ki = ki.repeat_interleave(group, dim=1)
                vi = vi.repeat_interleave(group, dim=1)

            if qlen == klen:
                out = F.scaled_dot_product_attention(
                    qi, ki, vi, scale=self.scale, is_causal=True
                )
            else:
                q_pos = torch.arange(klen - qlen, klen, device=q.device)
                k_pos = torch.arange(klen, device=q.device)
                mask = q_pos[:, None] >= k_pos[None, :]
                out = F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=mask, scale=self.scale
                )
            outs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)

    def _decode(self, q, ctx) -> torch.Tensor:
        # 显式指定 flash 时尊重用户选择，其余情况优先走自研 paged kernel：
        # 这是本项目的核心实现，装了 flash-attn 也不应该把它旁路掉。
        if _BACKEND == "flash":
            return self._decode_flash(q, ctx)
        if _BACKEND in ("auto", "cuda") and cuda_ops_available():
            return self._decode_paged(q, ctx, use_cuda=True)
        if _HAS_FLASH:
            return self._decode_flash(q, ctx)
        return self._decode_paged(q, ctx, use_cuda=False)

    def _decode_flash(self, q, ctx) -> torch.Tensor:
        if not _HAS_FLASH:
            raise RuntimeError("decode 指定了 flash 后端，但未安装 flash-attn")
        return flash_attn_with_kvcache(
            q.unsqueeze(1),
            self.k_cache,
            self.v_cache,
            cache_seqlens=ctx.context_lens,
            block_table=ctx.block_tables,
            softmax_scale=self.scale,
            causal=True,
        ).squeeze(1)

    def _decode_paged(self, q, ctx, use_cuda: bool) -> torch.Tensor:
        return paged_attention(
            q,
            self.k_cache,
            self.v_cache,
            ctx.block_tables,
            ctx.context_lens,
            self.k_cache.shape[1],
            self.scale,
            max_context_len=ctx.max_context_len,
            use_cuda=use_cuda,
        )
