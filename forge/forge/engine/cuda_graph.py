from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from forge.engine.batch import BatchBuffers
from forge.engine.sequence import Sequence

if TYPE_CHECKING:
    from forge.engine.model_runner import ModelRunner


class DecodeGraph:
    def __init__(self, runner: ModelRunner, batch_size: int, pool=None):
        self.runner = runner
        self.batch_size = batch_size
        self.buffers = BatchBuffers(
            max_tokens=batch_size,
            max_seqs=batch_size,
            max_model_len=runner.config.max_model_len,
            block_size=runner.block_size,
            device=runner.device,
            always_mrope=getattr(runner.model, "is_multimodal", False),
        )
        # 每个槽位必须是独立的 Sequence 对象：prepare_decode 会逐个写
        # block_table / context_len，共享同一个对象会让槽位互相覆盖。
        seqs = []
        for _ in range(batch_size):
            dummy = Sequence([0])
            dummy.block_table = [0]
            seqs.append(dummy)
        batch = self.buffers.prepare_decode(
            seqs, padded_size=batch_size, full_block_table=True
        )
        batch.max_context_len = runner.config.max_model_len


        stream = torch.cuda.Stream(device=runner.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                runner.forward_greedy(batch, is_prefill=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = runner.forward_greedy(batch, is_prefill=False)
        self.pool = self.graph.pool()

    @torch.inference_mode()
    def run(self, seqs: list[Sequence]) -> torch.Tensor:
        self.buffers.prepare_decode(
            seqs, padded_size=self.batch_size, full_block_table=True
        )
        self.graph.replay()
        return self.output[: len(seqs)]
