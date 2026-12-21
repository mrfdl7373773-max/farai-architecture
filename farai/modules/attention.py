"""
Gemma 4-inspired Hybrid Attention upgraded for Farai:
  - 5:1 Local Sliding-Window (standard 3D M-RoPE) to Global Full (p-RoPE + K=V)
  - QK-Norm + scale-free V-Norm + unity scaling when QK-Norm is active
  - Learned Attention Sinks (per-KV-head sink key with zero value), enabling
    stable long-context streaming AND guaranteeing NaN-free softmax on
    fully-padded left-padding rows
  - Native PyTorch SDPA `enable_gqa=True` (zero K/V repeat_interleave copies)
  - Hybrid Causal-Text / Intra-Image Bidirectional Attention Masking
  - Clean `use_cache=False` training path & bounded `LayerKVCache` decode path
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import FaraiConfig
from .cache import LayerKVCache
from .norm import RMSNorm
from .rope import MultimodalRotaryEmbedding, apply_rotary_pos_emb


def build_hybrid_attention_mask(
    q_len: int,
    kv_len: int,
    device: torch.device,
    q_start_pos: int = 0,
    kv_start_pos: int = 0,
    sliding_window: Optional[int] = None,
    key_valid_mask: Optional[Tensor] = None,
    q_bidir_group: Optional[Tensor] = None,
    k_bidir_group: Optional[Tensor] = None,
    has_sink: bool = False,
    q_doc_ids: Optional[Tensor] = None,
    k_doc_ids: Optional[Tensor] = None,
) -> Tensor:
    """
    Build boolean attention mask `(B_or_1, 1, q_len, kv_len + int(has_sink))`
    where `True` means attention is ALLOWED.

    Rules:
      1. Causal text: `k_pos <= q_pos`.
      2. Intra-image / intra-frame bidirectional: if `q_group > 0` and
         `q_group == k_group`, attention is allowed bidirectionally.
      3. Sliding window (local layers): `0 <= q_pos - k_pos < W` for causal,
         and `|q_pos - k_pos| < W` for bidirectional spans.
      4. Padding mask: keys with `key_valid_mask == False` are never attended.
      5. Sink token (index 0 when `has_sink=True`) is ALWAYS allowed so no
         query row ever becomes all-False (prevents NaN gradients on left-pad).
      6. Packed sequence isolation: when `q_doc_ids` and `k_doc_ids` are provided,
         attention is strictly restricted to `q_doc == k_doc` (zero cross-document
         leakage in packed batches).
    """
    q_pos = torch.arange(q_start_pos, q_start_pos + q_len, device=device)[:, None]  # (Q, 1)
    k_pos = torch.arange(kv_start_pos, kv_start_pos + kv_len, device=device)[None, :]  # (1, K)

    allowed = k_pos <= q_pos  # (Q, K)

    if q_bidir_group is not None and k_bidir_group is not None:
        # q_bidir_group: (B, Q), k_bidir_group: (B, K)
        # Branchless: avoids data-dependent `.any()` graph breaks under torch.compile
        same_group = (q_bidir_group[:, :, None] > 0) & (
            q_bidir_group[:, :, None] == k_bidir_group[:, None, :]
        )  # (B, Q, K)
        allowed = allowed.unsqueeze(0) | same_group  # (B, Q, K)
    else:
        allowed = allowed.unsqueeze(0)  # (1, Q, K)

    if sliding_window is not None:
        in_window = (q_pos - k_pos).abs() < sliding_window  # (Q, K)
        allowed = allowed & in_window.unsqueeze(0)

    if q_doc_ids is not None and k_doc_ids is not None:
        same_doc = (q_doc_ids[:, :, None] == k_doc_ids[:, None, :]) & (q_doc_ids[:, :, None] >= 0)
        allowed = allowed & same_doc  # (B, Q, K)

    if key_valid_mask is not None:
        # key_valid_mask: (B, K) bool
        allowed = allowed & key_valid_mask[:, None, :]  # (B, Q, K)

    if has_sink:
        B_mask = allowed.shape[0]
        sink_col = torch.ones((B_mask, q_len, 1), dtype=torch.bool, device=device)
        allowed = torch.cat([sink_col, allowed], dim=-1)  # (B, Q, 1 + K)
    else:
        # Branchless fallback guaranteeing no all-False query rows -> zero NaN & zero graph breaks
        empty_rows = ~allowed.any(dim=-1, keepdim=True)  # (B, Q, 1)
        col0 = torch.arange(allowed.shape[-1], device=device).view(1, 1, -1) == 0
        allowed = allowed | (empty_rows & col0)

    return allowed.unsqueeze(1)  # (B_or_1, 1, Q, K_eff)


class Gemma4HybridAttention(nn.Module):
    """
    Hybrid Local/Global Grouped-Query Attention with 3D M-RoPE + p-RoPE,
    QK-Norm, Global K=V sharing, and Learned Attention Sinks.
    """

    def __init__(self, config: FaraiConfig, is_global: bool):
        super().__init__()
        self.is_global = is_global
        self.num_heads = config.num_heads
        self.num_kv_heads = (
            config.num_global_kv_heads if is_global else config.num_kv_heads
        )
        self.head_dim = config.global_head_dim if is_global else config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = None if is_global else config.sliding_window_size
        self.k_eq_v = is_global and config.global_k_eq_v
        self.qk_norm = config.qk_norm
        self.use_attention_sinks = config.use_attention_sinks
        self.scale = 1.0 if self.qk_norm else (self.head_dim**-0.5)

        self.q_proj = nn.Linear(config.dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, self.num_kv_heads * self.head_dim, bias=False)
        if not self.k_eq_v:
            self.v_proj: Optional[nn.Linear] = nn.Linear(
                config.dim, self.num_kv_heads * self.head_dim, bias=False
            )
        else:
            self.v_proj = None
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.dim, bias=False)

        if self.qk_norm:
            self.q_norm: nn.Module = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True
            )
            self.k_norm: nn.Module = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True
            )
            self.v_norm: nn.Module = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=False
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()

        if self.use_attention_sinks:
            # Learned per-KV-head sink key direction; value is identically zero.
            self.sink_key = nn.Parameter(torch.zeros(1, self.num_kv_heads, 1, self.head_dim))
        else:
            self.register_parameter("sink_key", None)

        self.rotary = MultimodalRotaryEmbedding(
            head_dim=self.head_dim,
            base=config.global_rope_theta if is_global else config.local_rope_theta,
            partial_rotary_factor=(
                config.global_partial_rotary_factor if is_global else 1.0
            ),
            scaling_factor=config.rope_scaling_factor if is_global else 1.0,
            original_max_position_embeddings=config.rope_original_max_pos,
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        bidir_group_ids: Optional[Tensor] = None,
        layer_cache: Optional[LayerKVCache] = None,
        document_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """
        Args:
            x:               (B, T, D)
            position_ids:    (B, T) or (B, 3, T)
            attention_mask:  (B, T) bool/0-1 mask for the *new* tokens `x`
            bidir_group_ids: (B, T) long (>0 denotes intra-image bidirectional span)
            layer_cache:     optional `LayerKVCache` for incremental decoding

        Returns:
            output: (B, T, D)
            raw_kv: `(k, v)` for MTP cross-attention if needed on final layer
        """
        B, T, _ = x.shape
        q_start_pos = layer_cache.seen_tokens if layer_cache is not None else 0

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k_raw = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = (
            k_raw
            if self.k_eq_v
            else self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )

        q = self.q_norm(q)
        k = self.k_norm(k_raw)
        v = self.v_norm(v_raw)

        cos, sin = self.rotary(position_ids, dtype=q.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if layer_cache is not None:
            k_full, v_full, key_valid, k_bidir, kv_start_pos = layer_cache.update(
                k, v, key_valid_new=attention_mask, bidir_group_new=bidir_group_ids
            )
        else:
            k_full, v_full = k, v
            key_valid = (
                attention_mask.to(torch.bool) if attention_mask is not None else None
            )
            k_bidir = bidir_group_ids
            kv_start_pos = 0

        kv_len = k_full.shape[2]

        # Prepend learned sink key (with zero value) so attention can absorb excess mass
        if self.sink_key is not None:
            sk = self.sink_key.to(dtype=k_full.dtype).expand(B, -1, -1, -1)
            sv = torch.zeros_like(sk)
            k_sdpa = torch.cat([sk, k_full], dim=2)
            v_sdpa = torch.cat([sv, v_full], dim=2)
        else:
            k_sdpa, v_sdpa = k_full, v_full

        attn_mask = build_hybrid_attention_mask(
            q_len=T,
            kv_len=kv_len,
            device=x.device,
            q_start_pos=q_start_pos,
            kv_start_pos=kv_start_pos,
            sliding_window=self.sliding_window,
            key_valid_mask=key_valid,
            q_bidir_group=bidir_group_ids,
            k_bidir_group=k_bidir,
            has_sink=(self.sink_key is not None),
            q_doc_ids=document_ids,
            k_doc_ids=document_ids if layer_cache is None else None,
        )

        # Native PyTorch GQA without repeat_interleave copies
        out = F.scaled_dot_product_attention(
            q,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            scale=self.scale,
            enable_gqa=(self.num_kv_groups > 1),
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), (k_full, v_full)
