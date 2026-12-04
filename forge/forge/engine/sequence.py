from __future__ import annotations

from copy import copy
from enum import Enum, auto
from itertools import count

from forge.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    _ids = count()

    def __init__(self, token_ids: list[int], sampling_params: SamplingParams | None = None):
        sp = sampling_params or SamplingParams()
        self.multi_modal_inputs: dict | None = None
        self.mrope_positions = None
        self.mrope_delta = 0
        self.prompt_embeds = None
        self.seq_id = next(Sequence._ids)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.block_table: list[int] = []

        self.temperature = float(sp.temperature)
        self.max_tokens = int(sp.max_tokens)
        self.ignore_eos = bool(sp.ignore_eos)
        self.top_k = int(sp.top_k)
        self.top_p = float(sp.top_p)
        self.repetition_penalty = float(sp.repetition_penalty)
        self.seed = sp.seed
        self.stop_token_ids: set[int] = set(sp.stop_token_ids)
        self.stop_seqs: list[list[int]] = []
        self.finish_reason: str | None = None

    def __len__(self) -> int:
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i: int) -> list[int]:
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def hit_stop_seq(self) -> int | None:
        completion = self.completion_token_ids
        for stop in self.stop_seqs:
            n = len(stop)
            if n and len(completion) >= n and completion[-n:] == stop:
                return n
        return None
