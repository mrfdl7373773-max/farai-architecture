"""
Unified 3D Multimodal Rotary Position Embedding (M-RoPE) with Proportional
RoPE (p-RoPE / NoPE tail) and YaRN-style NTK-by-parts long-context scaling.

Design invariants:
  - Text & Audio tokens pass positions where t == h == w == seq_pos, which
    collapses *identically* to standard 1D RoPE (or 1D p-RoPE on global layers).
  - Image tokens pass (t_img, row, col), Video tokens pass (frame_t, row, col),
    supporting arbitrary dynamic aspect ratios and resolutions with zero hard
    grid-size cap.
  - Frequency pairs are interleaved across (t, h, w) so every axis receives both
    high-frequency local resolution and low-frequency global range.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


class MultimodalRotaryEmbedding(nn.Module):
    """
    Interleaved 3D M-RoPE + p-RoPE + optional YaRN NTK-by-parts context scaling.
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        scaling_factor: float = 1.0,
        original_max_position_embeddings: int = 8192,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.partial_rotary_factor = partial_rotary_factor
        self.scaling_factor = scaling_factor
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        rotary_dim = int(head_dim * partial_rotary_factor)
        rotary_dim = max(2, rotary_dim - (rotary_dim % 2))
        self.rotary_dim = rotary_dim
        self.attention_mscale = (
            0.1 * math.log(scaling_factor) + 1.0 if scaling_factor > 1.0 else 1.0
        )
        inv_freq, axis_map = self._build_buffers(device=None)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis_map", axis_map, persistent=False)

    def _build_buffers(self, device: torch.device | None) -> Tuple[Tensor, Tensor]:
        rotary_dim = self.rotary_dim
        num_pairs = rotary_dim // 2
        dim_idx = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
        base_inv_freq = 1.0 / (self.base ** (dim_idx / rotary_dim))
        if self.scaling_factor > 1.0:
            wavelengths = 2.0 * math.pi / base_inv_freq
            low_w = self.original_max_position_embeddings / self.beta_fast
            high_w = self.original_max_position_embeddings / self.beta_slow
            ramp = ((wavelengths - low_w) / max(1e-6, high_w - low_w)).clamp(0.0, 1.0)
            inv_freq = (1.0 - ramp) * base_inv_freq + ramp * (base_inv_freq / self.scaling_factor)
        else:
            inv_freq = base_inv_freq
        axis_map = torch.arange(num_pairs, dtype=torch.long, device=device) % 3
        return inv_freq, axis_map

    @torch.no_grad()
    def reset_buffers(self) -> None:
        """Re-populate non-persistent buffers after meta-device materialization."""
        dev = self.inv_freq.device
        if dev.type == "meta":
            return
        inv_freq, axis_map = self._build_buffers(device=dev)
        self.inv_freq.copy_(inv_freq)
        self.axis_map.copy_(axis_map)

    def forward(
        self,
        positions: Tensor,
        dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            positions:
                Either 1D/2D standard positions `(B, T)` or `(T,)`,
                OR 3D multimodal positions `(B, 3, T)` containing `(t, h, w)`.
            dtype: target dtype for cos/sin.

        Returns:
            cos, sin: tensors of shape `(B, 1, T, rotary_dim)`.
        """
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)  # (1, T)

        if positions.ndim == 2:
            # Fast 1D path: (B, T)
            freqs = torch.einsum("bt,f->btf", positions.float(), self.inv_freq)
        elif positions.ndim == 3 and positions.shape[1] == 3:
            # 3D M-RoPE path: positions is (B, 3, T) -> gather axis per freq pair
            # Selected positions per frequency: (B, T, num_pairs)
            pos_t = positions[:, 0, :].float()
            pos_h = positions[:, 1, :].float()
            pos_w = positions[:, 2, :].float()
            pos_stack = torch.stack([pos_t, pos_h, pos_w], dim=-1)  # (B, T, 3)
            pos_per_freq = pos_stack[:, :, self.axis_map]  # (B, T, num_pairs)
            freqs = pos_per_freq * self.inv_freq.view(1, 1, -1)
        else:
            raise ValueError(
                f"Expected positions of shape (B, T) or (B, 3, T), got {tuple(positions.shape)}"
            )

        emb = torch.cat([freqs, freqs], dim=-1)  # (B, T, rotary_dim)
        cos = (emb.cos() * self.attention_mscale).unsqueeze(1).to(dtype)
        sin = (emb.sin() * self.attention_mscale).unsqueeze(1).to(dtype)
        return cos, sin


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """
    Apply rotary embedding to the leading `rotary_dim` dimensions of `x`
    and leave the trailing `(head_dim - rotary_dim)` dimensions unrotated (NoPE).

    Args:
        x:   (B, H, T, head_dim)
        cos: (B, 1, T, rotary_dim) or broadcastable
        sin: (B, 1, T, rotary_dim) or broadcastable
    """
    rotary_dim = cos.shape[-1]
    if rotary_dim == x.shape[-1]:
        return (x * cos) + (_rotate_half(x) * sin)
    x_rot = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat([x_rot, x_nope], dim=-1)
