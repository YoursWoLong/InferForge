from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    temperature: float = 0.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        # 与 Config 一样用显式异常：python -O 会裁掉 assert。
        if self.temperature < 0.0:
            raise ValueError("temperature 必须 >= 0")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens 必须 > 0")
        if self.top_k < 0:
            raise ValueError("top_k 必须 >= 0（0 表示不限制）")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p 必须在 (0, 1]")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty 必须 > 0")
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        else:
            self.stop = list(self.stop)
        self.stop_token_ids = [int(x) for x in self.stop_token_ids]
        if self.seed is not None:
            self.seed = int(self.seed)
