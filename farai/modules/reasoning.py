"""
Reasoning & Agentic Auxiliary Heads for Farai.

Provides lightweight architectural hooks attached directly to backbone hidden
states for frontier test-time compute & RL workflows:
  - Process Value / Reward Head (`value_head`): predicts scalar step value
    V(h_t) for PPO/RLHF critics, Process Reward Models (PRM), and Best-of-N
    verification reranking.
  - Calibrated Confidence Head (`confidence_head`): predicts step confidence
    in (0, 1) to enable adaptive early stopping of `<|think|>` chains.
  - Reasoning Effort Conditioning (`effort_embed`): learned zero-initialized
    embedding for `off | low | medium | high` reasoning effort modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import FaraiConfig
from .norm import RMSNorm

ReasoningEffort = Literal["off", "low", "medium", "high"]

EFFORT_TO_ID: Dict[ReasoningEffort, int] = {
    "off": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}


@dataclass
class ReasoningHeadOutput:
    values: Tensor  # (B, T) scalar value / PRM score
    confidence: Tensor  # (B, T) in (0, 1)


class ReasoningHeads(nn.Module):
    """Lightweight Process Value / PRM, Confidence, and Effort Conditioning module."""

    def __init__(self, config: FaraiConfig):
        super().__init__()
        hidden = config.reasoning_head_hidden_dim or max(64, config.dim // 4)
        self.norm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.shared_fc = nn.Linear(config.dim, hidden, bias=False)
        self.value_proj = nn.Linear(hidden, 1, bias=True)
        self.conf_proj = nn.Linear(hidden, 1, bias=True)

        # Zero-init effort conditioning so default behavior is unchanged at step 0
        self.effort_embed = nn.Embedding(len(EFFORT_TO_ID), config.dim)
        nn.init.zeros_(self.effort_embed.weight)
        nn.init.zeros_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.zeros_(self.conf_proj.weight)
        nn.init.zeros_(self.conf_proj.bias)

    def get_effort_bias(
        self,
        effort: Optional[ReasoningEffort],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tensor]:
        if effort is None:
            return None
        if effort not in EFFORT_TO_ID:
            raise ValueError(f"Unknown reasoning effort {effort!r}; expected {list(EFFORT_TO_ID)}")
        idx = torch.tensor(EFFORT_TO_ID[effort], dtype=torch.long, device=device)
        return self.effort_embed(idx).to(dtype).view(1, 1, -1)

    def forward(self, hidden_states: Tensor) -> ReasoningHeadOutput:
        h = F.gelu(self.shared_fc(self.norm(hidden_states)), approximate="tanh")
        values = self.value_proj(h).squeeze(-1).float()
        confidence = torch.sigmoid(self.conf_proj(h).squeeze(-1).float())
        return ReasoningHeadOutput(values=values, confidence=confidence)
