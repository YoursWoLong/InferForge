from __future__ import annotations

import torch
import torch.nn as nn

from forge.layers.ops import add_rms_norm, rms_norm

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return rms_norm(x, self.weight, self.eps)

        return add_rms_norm(x, residual, self.weight, self.eps)
