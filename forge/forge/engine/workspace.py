from __future__ import annotations

import torch

CONTEXT_CHUNK = 128

_WORKSPACES: dict[torch.device, "PagedAttentionWorkspace"] = {}


class PagedAttentionWorkspace:
    """decode 阶段 partial softmax 的持久化缓冲。

    原来每次 decode 都重新分配 partial_out/m/l，长上下文和大 batch 下
    这部分分配与碎片开销很可观；改为按 (batch, max_model_len) 复用，
    CUDA Graph 捕获时形状也因此稳定。
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._buffers: dict[tuple[int, int, int, int], tuple] = {}

    def get(
        self,
        num_seqs: int,
        num_heads: int,
        head_size: int,
        max_context_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_chunks = max(1, (int(max_context_len) + CONTEXT_CHUNK - 1) // CONTEXT_CHUNK)
        key = (num_seqs, num_heads, num_chunks, head_size)
        buffers = self._buffers.get(key)
        if buffers is None:
            buffers = (
                torch.empty(
                    (num_seqs, num_heads, num_chunks, head_size),
                    dtype=torch.float32,
                    device=self.device,
                ),
                torch.empty(
                    (num_seqs, num_heads, num_chunks),
                    dtype=torch.float32,
                    device=self.device,
                ),
                torch.empty(
                    (num_seqs, num_heads, num_chunks),
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
            self._buffers[key] = buffers
        return buffers

    def clear(self) -> None:
        self._buffers.clear()

    @property
    def nbytes(self) -> int:
        total = 0
        for buffers in self._buffers.values():
            for buffer in buffers:
                total += buffer.numel() * buffer.element_size()
        return total


def paged_workspace(device: torch.device) -> PagedAttentionWorkspace:
    workspace = _WORKSPACES.get(device)
    if workspace is None:
        workspace = PagedAttentionWorkspace(device)
        _WORKSPACES[device] = workspace
    return workspace


def clear_paged_workspaces() -> None:
    for workspace in _WORKSPACES.values():
        workspace.clear()
    _WORKSPACES.clear()
