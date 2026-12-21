"""
Scale-Consistent Attention Residuals (Full AttnRes & Block AttnRes).

Upgrades over v1:
  - Supports scale-consistent `mean` block reduction so an active `partial_sum`
    (1..k sublayers) has the same magnitude order as completed blocks and `h0`.
  - Adds a learned scalar temperature (log_scale) initialized gently so depth
    routing starts uniform (zero-init pseudo-query) and can sharpen cleanly.
  - Strictly token-local across the sequence axis, guaranteeing exact numerical
    equivalence between full-sequence prefill and cached token-by-token decode.
"""

from __future__ import annotations

from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .norm import RMSNorm


class AttentionResidual(nn.Module):
    """
    Depth-wise softmax attention over preceding block/sublayer representations:
        alpha_{i -> l} = softmax_i( exp(log_scale) * w_l^T RMSNorm(v_i) )
        h_l            = sum_i alpha_{i -> l} v_i
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim))
        self.key_norm = RMSNorm(dim, eps=eps)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, states: List[Tensor]) -> Tensor:
        if len(states) == 1:
            return states[0]

        # Stack along depth dimension: (N, B, T, D)
        values = torch.stack(states, dim=0)
        keys = self.key_norm(values)
        scale = self.log_scale.float().clamp(-4.0, 4.0).exp()
        logits = torch.einsum("d,nbtd->nbt", self.query.float(), keys.float()) * scale
        weights = F.softmax(logits, dim=0).to(values.dtype)
        return torch.einsum("nbt,nbtd->btd", weights, values)


class BlockAttnResState:
    """
    Manages the depth-wise representation bank for Full AttnRes or Block AttnRes.

    In `block` mode with `reduce="mean"`:
      - Completed blocks store `mean(sublayer outputs in block)`
      - Active block exposes `partial_sum / in_block_count`
      This eliminates the magnitude jump between a 1-sublayer partial state,
      a completed N-sublayer block, and the normalized initial embedding h0.
    """

    def __init__(
        self,
        initial_state: Tensor,
        mode: Literal["block", "full"] = "block",
        sublayers_per_block: int = 8,
        reduce: Literal["mean", "sum"] = "mean",
    ):
        self.mode = mode
        self.sublayers_per_block = max(1, sublayers_per_block)
        self.reduce = reduce
        self.blocks: List[Tensor] = [initial_state]
        self.partial_sum: Optional[Tensor] = None
        self.in_block_count: int = 0

    def get_candidates(self) -> List[Tensor]:
        if self.mode == "full" or self.partial_sum is None:
            return self.blocks
        active = (
            self.partial_sum / float(self.in_block_count)
            if self.reduce == "mean"
            else self.partial_sum
        )
        return [*self.blocks, active]

    def update(self, sublayer_out: Tensor) -> None:
        if self.mode == "full":
            self.blocks.append(sublayer_out)
            return

        if self.partial_sum is None:
            self.partial_sum = sublayer_out
        else:
            self.partial_sum = self.partial_sum + sublayer_out

        self.in_block_count += 1
        if self.in_block_count >= self.sublayers_per_block:
            completed = (
                self.partial_sum / float(self.in_block_count)
                if self.reduce == "mean"
                else self.partial_sum
            )
            self.blocks.append(completed)
            self.partial_sum = None
            self.in_block_count = 0
