from __future__ import annotations


class IncrementalDetokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pending: list[int] = []

    def push(self, token_id: int) -> str:
        self.pending.append(token_id)
        text = self.tokenizer.decode(self.pending, skip_special_tokens=True)
        if "\ufffd" in text:
            return ""
        self.pending.clear()
        return text

    def end(self) -> str:
        if not self.pending:
            return ""
        text = self.tokenizer.decode(self.pending, skip_special_tokens=True)
        self.pending.clear()
        return text
