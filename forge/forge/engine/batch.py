from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from forge.engine.sequence import Sequence


@dataclass
class Batch:
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor | None
    temperatures: torch.Tensor
    top_ks: torch.Tensor
    top_ps: torch.Tensor
    repetition_penalties: torch.Tensor
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    max_context_len: int = 0
    inputs_embeds: torch.Tensor | None = None


class BatchBuffers:
    def __init__(
        self,
        max_tokens: int,
        max_seqs: int,
        max_model_len: int,
        block_size: int,
        device: torch.device,
        always_mrope: bool = False,
    ):
        self.max_tokens = max_tokens
        self.always_mrope = always_mrope
        self.max_seqs = max_seqs
        self.block_size = block_size
        self.device = device
        max_blocks = (max_model_len + block_size - 1) // block_size

        self.input_ids = self._buffer((max_tokens,), torch.int64)
        self.positions = self._buffer((max_tokens,), torch.int64)
        self.mrope = self._buffer((3, max_tokens), torch.int64)
        self.slot_mapping = self._buffer((max_tokens,), torch.int32)
        self.cu_seqlens_q = self._buffer((max_seqs + 1,), torch.int32)
        self.cu_seqlens_k = self._buffer((max_seqs + 1,), torch.int32)
        self.context_lens = self._buffer((max_seqs,), torch.int32)
        self.block_tables = self._buffer((max_seqs, max_blocks), torch.int32)
        self.temperatures = self._buffer((max_seqs,), torch.float32)
        self.top_ks = self._buffer((max_seqs,), torch.int32)
        self.top_ps = self._buffer((max_seqs,), torch.float32)
        self.repetition_penalties = self._buffer((max_seqs,), torch.float32)

    def _buffer(self, shape: tuple[int, ...], dtype: torch.dtype):
        cpu = torch.empty(shape, dtype=dtype, pin_memory=True)
        gpu = torch.empty(shape, dtype=dtype, device=self.device)
        return cpu, cpu.numpy(), gpu

    def _upload(self, name: str, rows: int, cols: int | None = None) -> torch.Tensor:
        cpu, _, gpu = getattr(self, name)
        if cols is None:
            gpu[:rows].copy_(cpu[:rows], non_blocking=True)
            return gpu[:rows]
        gpu[:rows, :cols].copy_(cpu[:rows, :cols], non_blocking=True)
        return gpu[:rows, :cols]

    def _upload_mrope(self, size: int) -> torch.Tensor:
        cpu, _, gpu = self.mrope
        gpu[:, :size].copy_(cpu[:, :size], non_blocking=True)
        return gpu[:, :size]

    def _sampling_params(self, seqs: list[Sequence], size: int):
        _, temps, _ = self.temperatures
        _, top_ks, _ = self.top_ks
        _, top_ps, _ = self.top_ps
        _, penalties, _ = self.repetition_penalties
        for i, seq in enumerate(seqs):
            temps[i] = seq.temperature
            top_ks[i] = seq.top_k
            top_ps[i] = seq.top_p
            penalties[i] = seq.repetition_penalty
        if size > len(seqs):
            temps[len(seqs) : size] = 0
            top_ks[len(seqs) : size] = 0
            top_ps[len(seqs) : size] = 1
            penalties[len(seqs) : size] = 1
        return (
            self._upload("temperatures", size),
            self._upload("top_ks", size),
            self._upload("top_ps", size),
            self._upload("repetition_penalties", size),
        )

    def prepare_prefill(self, seqs: list[Sequence]) -> Batch:
        _, input_ids, _ = self.input_ids
        _, positions, _ = self.positions
        _, mrope, _ = self.mrope
        use_mrope = self.always_mrope or any(seq.mrope_positions is not None for seq in seqs)
        _, slots, _ = self.slot_mapping
        _, cu_q, _ = self.cu_seqlens_q
        _, cu_k, _ = self.cu_seqlens_k
        _, tables, _ = self.block_tables

        num_tokens = 0
        slot = 0
        max_q = 0
        max_k = 0
        max_table_len = 0
        has_cached_prefix = False
        cu_q[0] = 0
        cu_k[0] = 0

        for i, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens
            end = start + count
            input_ids[num_tokens : num_tokens + count] = seq.token_ids[start:end]
            positions[num_tokens : num_tokens + count] = np.arange(start, end)
            if use_mrope:
                if seq.mrope_positions is None:
                    mrope[:, num_tokens : num_tokens + count] = np.arange(start, end)
                else:
                    mrope[:, num_tokens : num_tokens + count] = seq.mrope_positions[:, start:end]
            num_tokens += count
            cu_q[i + 1] = num_tokens
            cu_k[i + 1] = cu_k[i] + end
            max_q = max(max_q, count)
            max_k = max(max_k, end)
            has_cached_prefix |= start > 0

            table_len = len(seq.block_table)
            max_table_len = max(max_table_len, table_len)
            if not table_len:
                continue
            tables[i, :table_len] = seq.block_table
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for block_idx in range(start_block, end_block):
                block_start = seq.block_table[block_idx] * self.block_size
                lo = start % self.block_size if block_idx == start_block else 0
                hi = end - block_idx * self.block_size if block_idx == end_block - 1 else self.block_size
                count_in_block = hi - lo
                slots[slot : slot + count_in_block] = np.arange(
                    block_start + lo, block_start + hi
                )
                slot += count_in_block

        if num_tokens > self.max_tokens:
            raise RuntimeError(f"batch token 数超过预分配容量: {num_tokens}")
        temps, top_ks, top_ps, penalties = self._sampling_params(seqs, len(seqs))
        return Batch(
            input_ids=self._upload("input_ids", num_tokens),
            positions=self._upload_mrope(num_tokens) if use_mrope else self._upload("positions", num_tokens),
            slot_mapping=self._upload("slot_mapping", slot),
            block_tables=self._upload("block_tables", len(seqs), max_table_len)
            if has_cached_prefix
            else None,
            cu_seqlens_q=self._upload("cu_seqlens_q", len(seqs) + 1),
            cu_seqlens_k=self._upload("cu_seqlens_k", len(seqs) + 1),
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            max_context_len=max_k,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            repetition_penalties=penalties,
        )

    def prepare_decode(
        self,
        seqs: list[Sequence],
        padded_size: int | None = None,
        full_block_table: bool = False,
    ) -> Batch:
        size = padded_size or len(seqs)
        _, input_ids, _ = self.input_ids
        _, positions, _ = self.positions
        _, mrope, _ = self.mrope
        use_mrope = self.always_mrope or any(seq.mrope_positions is not None for seq in seqs)
        _, slots, _ = self.slot_mapping
        _, context_lens, _ = self.context_lens
        _, tables, _ = self.block_tables

        max_table_len = 0
        max_context_len = 1
        for i, seq in enumerate(seqs):
            input_ids[i] = seq.last_token
            positions[i] = len(seq) - 1
            if use_mrope:
                position = len(seq) - 1 if seq.mrope_positions is None else seq.mrope_delta + len(seq) - 1
                mrope[:, i] = position
            context_lens[i] = len(seq)
            slots[i] = (
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )
            table_len = len(seq.block_table)
            tables[i, :table_len] = seq.block_table
            max_table_len = max(max_table_len, table_len)
            max_context_len = max(max_context_len, len(seq))

        if size > len(seqs):
            input_ids[len(seqs) : size] = 0
            positions[len(seqs) : size] = 0
            if use_mrope:
                mrope[:, len(seqs) : size] = 0
            context_lens[len(seqs) : size] = 0
            slots[len(seqs) : size] = -1
        temps, top_ks, top_ps, penalties = self._sampling_params(seqs, size)
        if full_block_table:
            max_table_len = tables.shape[1]
        return Batch(
            input_ids=self._upload("input_ids", size),
            positions=self._upload_mrope(size) if use_mrope else self._upload("positions", size),
            slot_mapping=self._upload("slot_mapping", size),
            block_tables=self._upload("block_tables", size, max_table_len),
            context_lens=self._upload("context_lens", size),
            max_context_len=max_context_len,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            repetition_penalties=penalties,
        )
