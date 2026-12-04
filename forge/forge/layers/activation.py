from __future__ import annotations

import torch
import torch.nn as nn

from forge.layers.ops import silu_and_mul

class SiluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(x)
