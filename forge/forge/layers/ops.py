from __future__ import annotations

import torch
import torch.nn.functional as F

_C = None
_WARNED = False
# 默认复用 decode 的 partial 缓冲；设为 "alloc" 可回到每步重新分配，便于对照实验
_WORKSPACE_POLICY = ["reuse"]

def _ext():
    global _C, _WARNED
    if _C is not None:
        return _C
    try:
        from forge import _C as ext

        _C = ext
    except Exception as e:
        if not _WARNED:
            print(f"[forge] CUDA 扩展未加载，走 PyTorch 兜底: {e}")
            _WARNED = True
        _C = False
    return _C

def cuda_ops_available() -> bool:
    # 给 attention 层判断能否走自研 CUDA kernel 用；未编译扩展时返回 False
    return _ext() is not False


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    ext = _ext()
    if ext:
        return ext.rms_norm(x, weight, eps)

    orig = x.dtype
    x_f = x.float()
    var = x_f.pow(2).mean(dim=-1, keepdim=True)
    x_f = x_f * torch.rsqrt(var + eps)
    return (x_f * weight.float()).to(orig)

def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _ext()
    if ext:
        return ext.add_rms_norm(x, residual, weight, eps)
    summed = x + residual
    return rms_norm(summed, weight, eps), summed


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    ext = _ext()
    if ext:
        return ext.silu_and_mul(x)
    d = x.shape[-1] // 2
    gate, up = x[..., :d], x[..., d:]
    return F.silu(gate) * up

def rotary_embedding(positions, query, key, cos_sin_cache, is_neox=True) -> None:
    ext = _ext()
    if ext:
        ext.rotary_embedding(positions, query, key, cos_sin_cache, is_neox)
        return

    rot_dim = cos_sin_cache.shape[-1]
    half = rot_dim // 2
    cos = cos_sin_cache[positions, :half].unsqueeze(1).to(query.dtype)
    sin = cos_sin_cache[positions, half:].unsqueeze(1).to(query.dtype)

    def apply(t):
        x1, x2 = t[..., :half], t[..., half:rot_dim]

        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        if t.shape[-1] > rot_dim:
            return torch.cat((rotated, t[..., rot_dim:]), dim=-1)
        return rotated

    query.copy_(apply(query))
    key.copy_(apply(key))

def reshape_and_cache(key, value, key_cache, value_cache, slot_mapping) -> None:
    ext = _ext()
    if ext:
        ext.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
        return

    valid = slot_mapping >= 0
    slots = slot_mapping[valid].long()
    if slots.numel() == 0:
        return
    key_cache.view(-1, key_cache.shape[-2], key_cache.shape[-1]).index_copy_(
        0, slots, key[valid]
    )
    value_cache.view(-1, value_cache.shape[-2], value_cache.shape[-1]).index_copy_(
        0, slots, value[valid]
    )

def paged_attention(
    query,
    key_cache,
    value_cache,
    block_tables,
    context_lens,
    block_size,
    scale,
    max_context_len: int | None = None,
    use_cuda: bool = True,
):
    if max_context_len is None:
        max_context_len = int(context_lens.max().item())
    ext = _ext()
    if ext and use_cuda:
        workspace = None
        if _WORKSPACE_POLICY[0] == "reuse":
            from forge.engine.workspace import paged_workspace

            workspace = paged_workspace(query.device).get(
                query.shape[0], query.shape[1], query.shape[2], int(max_context_len)
            )
        empty = query.new_empty(0, dtype=torch.float32)
        partial_out, partial_m, partial_l = workspace or (empty, empty, empty)
        return ext.paged_attention(
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            block_size,
            scale,
            int(max_context_len),
            partial_out,
            partial_m,
            partial_l,
        )

    num_seqs, num_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[2]
    max_ctx = int(max_context_len)
    lengths = context_lens.tolist()
    tables = block_tables.tolist()
    keys = []
    values = []
    for s, ctx in enumerate(lengths):
        block_ids = tables[s][: (ctx + block_size - 1) // block_size]
        if block_ids:
            ids = torch.tensor(block_ids, dtype=torch.long, device=query.device)
            k = key_cache.index_select(0, ids).reshape(-1, num_kv_heads, head_dim)[:ctx]
            v = value_cache.index_select(0, ids).reshape(-1, num_kv_heads, head_dim)[:ctx]
        else:
            k = query.new_empty(0, num_kv_heads, head_dim)
            v = query.new_empty(0, num_kv_heads, head_dim)
        keys.append(F.pad(k, (0, 0, 0, 0, 0, max_ctx - ctx)))
        values.append(F.pad(v, (0, 0, 0, 0, 0, max_ctx - ctx)))

    k = torch.stack(keys)
    v = torch.stack(values)
    group = num_heads // num_kv_heads
    k = k.repeat_interleave(group, dim=2).transpose(1, 2)
    v = v.repeat_interleave(group, dim=2).transpose(1, 2)
    q = query.unsqueeze(2)
    valid = torch.arange(max_ctx, device=query.device)[None, :] < context_lens[:, None]
    mask = valid[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    out = out.squeeze(2)
    return torch.where(context_lens[:, None, None] > 0, out, torch.zeros_like(out))

def w8a16_gemm(A: torch.Tensor, W: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    ext = _ext()
    if ext and hasattr(ext, "w8a16_gemm"):
        return ext.w8a16_gemm(A, W, scale)

    w_fp = W.to(dtype=torch.float32) * scale.to(dtype=torch.float32).reshape(-1, 1)
    return F.linear(A, w_fp.to(dtype=A.dtype))


def w4a16_gemm(
    A: torch.Tensor,
    W: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """W4A16 权重打包 GEMM。

    W 是 uint8 打包权重 [N, K//2]（低半字节在前），scale 是 [N, K//g]。
    没有编到扩展时按同样语义反量化后走 F.linear，保证功能可对拍。
    """
    ext = _ext()
    if ext and hasattr(ext, "w4a16_gemm"):
        return ext.w4a16_gemm(A, W, scale, int(group_size))

    from forge.quantization.formats import dequantize_weight

    k = W.shape[-1] * 2
    w_fp = dequantize_weight(W, scale, 4, int(group_size), k, torch.float32)
    return F.linear(A, w_fp.to(dtype=A.dtype))


def w8a8_gemm(A: torch.Tensor, W: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    ext = _ext()
    if ext and hasattr(ext, "w8a8_gemm"):
        return ext.w8a8_gemm(A, W, weight_scale)

    shape = A.shape
    flat = A.reshape(-1, shape[-1]).float()
    a_scale = flat.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    qa = (flat / a_scale[:, None]).round().clamp(-127, 127)
    qw = W.float()
    out = qa @ qw.T
    out = out * a_scale[:, None] * weight_scale.reshape(1, -1).to(out.dtype)
    return out.reshape(*shape[:-1], W.shape[0]).to(A.dtype)
