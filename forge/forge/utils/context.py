from __future__ import annotations

from dataclasses import dataclass

import torch

from forge.engine.batch import Batch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    max_context_len: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None


_CONTEXT = Context()


def get_context() -> Context:
    return _CONTEXT


def set_context(is_prefill: bool, batch: Batch | None = None, **kwargs) -> None:
    global _CONTEXT
    if batch is not None:
        _CONTEXT = Context(
            is_prefill=is_prefill,
            cu_seqlens_q=batch.cu_seqlens_q,
            cu_seqlens_k=batch.cu_seqlens_k,
            max_seqlen_q=batch.max_seqlen_q,
            max_seqlen_k=batch.max_seqlen_k,
            max_context_len=batch.max_context_len,
            slot_mapping=batch.slot_mapping,
            context_lens=batch.context_lens,
            block_tables=batch.block_tables,
        )
        return
    _CONTEXT = Context(is_prefill=is_prefill, **kwargs)


def reset_context() -> None:
    global _CONTEXT
    _CONTEXT = Context()
