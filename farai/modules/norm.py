"""
Normalization layers and numerically safe fp32 logit softcapping.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization computed in float32 for numerical
    stability under bf16/fp16 autocast, with optional learnable affine scale.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        w_fp32 = self.weight.float() if self.weight is not None else None
        if hasattr(F, "rms_norm"):
            normed = F.rms_norm(x_fp32, (self.dim,), weight=w_fp32, eps=self.eps)
        else:
            normed = x_fp32 * torch.rsqrt(
                x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps
            )
            if w_fp32 is not None:
                normed = normed * w_fp32
        return normed.to(orig_dtype)


def apply_logit_softcap(logits: Tensor, cap: Optional[float]) -> Tensor:
    """
    Apply Gemma-style tanh logit softcapping strictly in float32 to prevent
    bf16 saturation and gradient distortion near +/- cap.
    """
    if cap is None:
        return logits
    orig_dtype = logits.dtype
    capped = torch.tanh(logits.float() / cap) * cap
    return capped.to(orig_dtype)
