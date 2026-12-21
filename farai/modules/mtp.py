"""
Upgraded Multi-Step Unrolled Multi-Token Prediction (MTP) Drafter & Trained
Clustered Vocab Head for Farai.

Upgrades over v1:
  1. True Multi-Step Unrolled MTP Training (`mtp_num_steps = K`):
     Trains steps k=1..K via a recursive `state_to_main` bridge so training
     and autoregressive `draft()` inference share the EXACT same recurrence.
  2. Zero-Masked Ignored Tokens:
     Positions where `next_token_ids == -100` (padding / multimodal prefix)
     receive zero token embeddings instead of corrupting token ID 0.
  3. Cached Cross-Attention K/V Projections:
     `project_main_kv(main_kv)` computes cross-K/V ONCE per draft sequence
     instead of redundantly re-projecting O(S) prefix keys on every draft step.
  4. Bounded Local Self-KV Cache inside MTP Drafter (`LayerKVCache`).
  5. Trained `ClusteredVocabHead`:
     Adds explicit `cluster_routing_loss` so `cluster_proj` receives real
     gradients during training, plus `sync_centroids_from_weights()` helper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import FaraiConfig
from ..losses import chunked_cross_entropy_loss, cluster_routing_loss
from .attention import build_hybrid_attention_mask
from .cache import LayerKVCache
from .moe import GatedFFN
from .norm import RMSNorm, apply_logit_softcap
from .rope import MultimodalRotaryEmbedding, apply_rotary_pos_emb


class TrainedClusteredVocabHead(nn.Module):
    """
    Two-stage Clustered Top-K LM Head with live router supervision.
    Reduces inference matmul from `D x 262,144` to `D x (top_k * cluster_size)`.
    """

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        num_clusters: int = 1024,
        top_k: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.num_clusters = min(num_clusters, vocab_size)
        self.top_k = min(top_k, self.num_clusters)
        self.cluster_size = math.ceil(vocab_size / self.num_clusters)
        self.padded_vocab = self.num_clusters * self.cluster_size

        self.cluster_proj = nn.Linear(dim, self.num_clusters, bias=False)
        self.token_weight = nn.Parameter(torch.empty(self.padded_vocab, dim))
        nn.init.normal_(self.token_weight, mean=0.0, std=dim**-0.5)

    @torch.no_grad()
    def sync_centroids_from_weights(self) -> None:
        """
        Initialize or refresh `cluster_proj.weight` from the mean embedding of
        each cluster's tokens in `token_weight`.
        """
        w = self.token_weight.view(self.num_clusters, self.cluster_size, self.dim)
        centroids = w.mean(dim=1)
        self.cluster_proj.weight.copy_(centroids)

    def compute_training_losses(
        self,
        x: Tensor,
        targets: Tensor,
        softcap: Optional[float] = None,
        chunk_size: int = 1024,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute BOTH chunked token LM loss AND explicit cluster-routing CE loss
        so `cluster_proj` always receives informative gradients.
        """
        lm_loss = chunked_cross_entropy_loss(
            hidden_states=x,
            weight=self.token_weight[: self.vocab_size],
            targets=targets,
            softcap=softcap,
            chunk_size=chunk_size,
        )
        cluster_logits = self.cluster_proj(x)
        c_loss = cluster_routing_loss(
            cluster_logits=cluster_logits,
            targets=targets,
            cluster_size=self.cluster_size,
        )
        return lm_loss, c_loss

    def forward_full(self, x: Tensor, softcap: Optional[float] = None) -> Tensor:
        logits = F.linear(x, self.token_weight[: self.vocab_size])
        return apply_logit_softcap(logits, softcap)

    def forward_candidates(
        self,
        x: Tensor,
        softcap: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Fast two-stage decoding: evaluate only top-k clusters.
        Returns:
            cand_logits: (B, T, K * cluster_size)
            cand_ids:    (B, T, K * cluster_size)
        """
        B, T, _ = x.shape
        cluster_scores = self.cluster_proj(x).float()
        _, top_clusters = torch.topk(cluster_scores, self.top_k, dim=-1)  # (B, T, K)

        offsets = torch.arange(self.cluster_size, device=x.device)
        cand_ids = (top_clusters.unsqueeze(-1) * self.cluster_size + offsets).view(B, T, -1)

        cand_weights = self.token_weight[cand_ids]  # (B, T, K*C, D)
        cand_logits = torch.einsum("btd,btcd->btc", x, cand_weights)
        cand_logits = apply_logit_softcap(cand_logits, softcap)
        cand_logits = cand_logits.masked_fill(cand_ids >= self.vocab_size, float("-inf"))
        return cand_logits, cand_ids


class MTPTransformerBlock(nn.Module):
    """
    Single MTP Drafter layer with native GQA, bounded local self-KV cache,
    and cacheable cross-attention projections to the main model's final KV.
    """

    def __init__(
        self,
        config: FaraiConfig,
        is_global: bool,
        main_kv_heads: int,
        main_head_dim: int,
    ):
        super().__init__()
        self.is_global = is_global
        self.dim = config.mtp_dim
        self.num_heads = config.mtp_num_heads
        self.num_kv_heads = config.mtp_num_kv_heads
        self.head_dim = config.mtp_head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = None if is_global else config.mtp_sliding_window_size
        self.scale = 1.0 if config.qk_norm else (self.head_dim**-0.5)

        # Self-attention
        self.pre_self_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(self.dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.dim, bias=False)
        self.post_self_norm = RMSNorm(
            self.dim, eps=config.rms_norm_eps, elementwise_affine=config.post_norm_affine
        )

        if config.qk_norm:
            self.q_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.v_norm: nn.Module = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=False
            )
            self.cross_q_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.cross_k_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = self.k_norm = self.v_norm = nn.Identity()
            self.cross_q_norm = self.cross_k_norm = nn.Identity()

        self.rotary = MultimodalRotaryEmbedding(
            head_dim=self.head_dim,
            base=config.global_rope_theta if is_global else config.local_rope_theta,
            partial_rotary_factor=(
                config.global_partial_rotary_factor if is_global else 1.0
            ),
        )

        # Cross-attention to main model's final global layer KV cache
        main_kv_dim = main_kv_heads * main_head_dim
        self.pre_cross_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.cross_q_proj = nn.Linear(self.dim, self.num_heads * self.head_dim, bias=False)
        self.cross_k_proj = nn.Linear(main_kv_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.cross_v_proj = nn.Linear(main_kv_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.cross_o_proj = nn.Linear(self.num_heads * self.head_dim, self.dim, bias=False)
        self.post_cross_norm = RMSNorm(
            self.dim, eps=config.rms_norm_eps, elementwise_affine=config.post_norm_affine
        )

        # Fused GeGLU / SwiGLU FFN
        self.pre_ffn_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.ffn = GatedFFN(
            self.dim, config.mtp_intermediate_dim, activation=config.ffn_activation
        )
        self.post_ffn_norm = RMSNorm(
            self.dim, eps=config.rms_norm_eps, elementwise_affine=config.post_norm_affine
        )

    def project_main_kv(self, main_kv: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        """Pre-project main model KV into MTP KV space (called ONCE per draft call)."""
        main_k, main_v = main_kv  # (B, H_main, S, D_main)
        B, _, S, _ = main_k.shape
        main_k_flat = main_k.transpose(1, 2).contiguous().view(B, S, -1)
        main_v_flat = main_v.transpose(1, 2).contiguous().view(B, S, -1)
        ck = self.cross_k_norm(
            self.cross_k_proj(main_k_flat)
            .view(B, S, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        cv = (
            self.cross_v_proj(main_v_flat)
            .view(B, S, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        return ck, cv

    def forward(
        self,
        x: Tensor,
        projected_main_kv: Tuple[Tensor, Tensor],
        self_cache: Optional[LayerKVCache] = None,
        self_attention_mask: Optional[Tensor] = None,
        cross_attn_mask: Optional[Tensor] = None,
        document_ids: Optional[Tensor] = None,
    ) -> Tensor:
        B, T, _ = x.shape
        q_start = self_cache.seen_tokens if self_cache is not None else 0

        # 1. Causal self-attention over drafted tokens
        h = self.pre_self_norm(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_norm(self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2))

        positions = torch.arange(q_start, q_start + T, device=x.device).unsqueeze(0).expand(B, -1)
        cos, sin = self.rotary(positions, dtype=q.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if self_cache is not None:
            k_full, v_full, key_valid, _, kv_start = self_cache.update(
                k, v, key_valid_new=self_attention_mask
            )
        else:
            k_full, v_full = k, v
            key_valid = (
                self_attention_mask.to(torch.bool) if self_attention_mask is not None else None
            )
            kv_start = 0

        self_mask = build_hybrid_attention_mask(
            q_len=T,
            kv_len=k_full.shape[2],
            device=x.device,
            q_start_pos=q_start,
            kv_start_pos=kv_start,
            sliding_window=self.sliding_window,
            key_valid_mask=key_valid,
            has_sink=False,
            q_doc_ids=document_ids,
            k_doc_ids=document_ids if self_cache is None else None,
        )
        self_out = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=self_mask,
            scale=self.scale,
            enable_gqa=(self.num_kv_groups > 1),
        )
        self_out = self_out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        x = x + self.post_self_norm(self.o_proj(self_out))

        # 2. Cross-attention to pre-projected main KV cache
        h_c = self.pre_cross_norm(x)
        cq = self.cross_q_norm(
            self.cross_q_proj(h_c).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        )
        ck, cv = projected_main_kv
        cross_out = F.scaled_dot_product_attention(
            cq,
            ck,
            cv,
            attn_mask=cross_attn_mask,
            scale=self.scale,
            enable_gqa=(self.num_kv_groups > 1),
        )
        cross_out = cross_out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        x = x + self.post_cross_norm(self.cross_o_proj(cross_out))

        # 3. FFN
        x = x + self.post_ffn_norm(self.ffn(self.pre_ffn_norm(x)))
        return x


@dataclass
class MTPTrainOutput:
    total_loss: Tensor
    lm_loss: Tensor
    cluster_loss: Optional[Tensor]
    steps_computed: int


class MultiStepMTPDrafter(nn.Module):
    """
    Multi-Step Unrolled MTP Drafter with:
      - Exact training/inference state recurrence (`state_to_main`)
      - Zero-masked ignored token embeddings (fixes `-100 -> 0` bug)
      - Cached Cross-KV projection in `draft()`
      - Chunked CE + Cluster routing supervision during training
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.config = config
        self.mtp_dim = config.mtp_dim
        self.depth = config.mtp_depth

        self.embed_tokens = nn.Embedding(config.vocab_size, config.mtp_dim)
        self.hidden_proj = nn.Linear(config.dim, config.mtp_dim, bias=False)
        self.embed_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)
        self.hidden_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)
        self.fusion_proj = nn.Linear(config.mtp_dim * 2, config.mtp_dim, bias=False)

        # Recursive bridge projecting MTP hidden state back to main-model dim for step k+1
        self.state_to_main = nn.Linear(config.mtp_dim, config.dim, bias=False)

        main_kv_heads = config.num_global_kv_heads
        main_head_dim = config.global_head_dim
        self.layers = nn.ModuleList(
            [
                MTPTransformerBlock(
                    config=config,
                    is_global=(i == config.mtp_depth - 1),
                    main_kv_heads=main_kv_heads,
                    main_head_dim=main_head_dim,
                )
                for i in range(config.mtp_depth)
            ]
        )
        self.final_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)

        self.use_clustered_head = config.mtp_use_clustered_head
        if self.use_clustered_head:
            self.clustered_head: Optional[TrainedClusteredVocabHead] = TrainedClusteredVocabHead(
                dim=config.mtp_dim,
                vocab_size=config.vocab_size,
                num_clusters=config.mtp_num_clusters,
                top_k=config.mtp_cluster_top_k,
            )
            self.lm_head: Optional[nn.Linear] = None
        else:
            self.clustered_head = None
            self.lm_head = nn.Linear(config.mtp_dim, config.vocab_size, bias=False)

    def _fuse_inputs(self, prev_hidden: Tensor, token_ids: Tensor) -> Tensor:
        """
        Fuse previous hidden state with next token embedding.
        Ignored positions (`token_ids < 0`, e.g. -100) are zero-masked instead
        of being silently mapped to token ID 0.
        """
        valid_tok = token_ids >= 0
        safe_ids = token_ids.clamp(min=0)
        tok_emb = self.embed_norm(self.embed_tokens(safe_ids))
        tok_emb = tok_emb * valid_tok.unsqueeze(-1).to(tok_emb.dtype)
        h_proj = self.hidden_norm(self.hidden_proj(prev_hidden))
        return self.fusion_proj(torch.cat([tok_emb, h_proj], dim=-1))

    @torch.no_grad()
    def resize_vocab(self, new_vocab_size: int) -> None:
        """Resize MTP token embeddings and output head (dense or clustered) in-place."""
        old_vocab = self.embed_tokens.num_embeddings
        if new_vocab_size == old_vocab:
            return
        device = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        n_copy = min(old_vocab, new_vocab_size)
        std = self.config.initializer_range

        new_emb = nn.Embedding(new_vocab_size, self.mtp_dim, device=device, dtype=dtype)
        nn.init.normal_(new_emb.weight, mean=0.0, std=std)
        new_emb.weight[:n_copy].copy_(self.embed_tokens.weight[:n_copy])
        self.embed_tokens = new_emb

        if self.use_clustered_head and self.clustered_head is not None:
            old_ch = self.clustered_head
            new_ch = TrainedClusteredVocabHead(
                dim=self.mtp_dim,
                vocab_size=new_vocab_size,
                num_clusters=self.config.mtp_num_clusters,
                top_k=self.config.mtp_cluster_top_k,
            ).to(device=device, dtype=dtype)
            new_ch.token_weight[:n_copy].copy_(old_ch.token_weight[:n_copy])
            new_ch.sync_centroids_from_weights()
            self.clustered_head = new_ch
        elif self.lm_head is not None:
            new_head = nn.Linear(self.mtp_dim, new_vocab_size, bias=False, device=device, dtype=dtype)
            nn.init.normal_(new_head.weight, mean=0.0, std=std)
            new_head.weight[:n_copy].copy_(self.lm_head.weight[:n_copy])
            self.lm_head = new_head

    def compute_unrolled_loss(
        self,
        main_hidden_states: Tensor,
        targets: Tensor,
        main_last_kv: Tuple[Tensor, Tensor],
        attention_mask: Optional[Tensor] = None,
        document_ids: Optional[Tensor] = None,
    ) -> MTPTrainOutput:
        """
        Multi-step unrolled training pass for k = 1 .. `config.mtp_num_steps`.
        At step k (1-indexed), predicts `targets[:, k:]` from
        `(prev_hidden_k, targets[:, k-1:-1])` with causal cross-attention to
        main prefix KV `[:, :, :-k, :]`.
        """
        B, T, _ = main_hidden_states.shape
        max_steps = min(self.config.mtp_num_steps, T - 1)
        device = main_hidden_states.device

        if max_steps <= 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return MTPTrainOutput(zero, zero, None, 0)

        # Pre-project full main KV ONCE for all unrolled steps!
        projected_full_kvs = [layer.project_main_kv(main_last_kv) for layer in self.layers]

        cur_hidden = main_hidden_states
        weighted_lm_loss = torch.zeros((), device=device, dtype=torch.float32)
        weighted_cluster_loss = torch.zeros((), device=device, dtype=torch.float32)
        weight_sum = 0.0

        for step in range(1, max_steps + 1):
            L_step = T - step
            # Align previous hidden state, conditioning token, and target token
            prev_h = cur_hidden[:, :L_step, :]
            cond_toks = targets[:, step - 1 : step - 1 + L_step]
            step_targets = targets[:, step : step + L_step]

            step_valid_mask = (
                attention_mask[:, :L_step] if attention_mask is not None else None
            )
            step_doc_ids = (
                document_ids[:, :L_step] if document_ids is not None else None
            )
            if document_ids is not None:
                # Prevent MTP unrolled targets & conditioning tokens from crossing packed doc boundaries
                same_doc_cond = document_ids[:, :L_step] == document_ids[:, step - 1 : step - 1 + L_step]
                same_doc_tgt = document_ids[:, :L_step] == document_ids[:, step : step + L_step]
                cond_toks = torch.where(same_doc_cond, cond_toks, torch.full_like(cond_toks, -100))
                step_targets = torch.where(same_doc_tgt, step_targets, torch.full_like(step_targets, -100))

            x = self._fuse_inputs(prev_h, cond_toks)

            # Causal cross-attention mask: position t attends to main KV positions <= t
            cross_mask = build_hybrid_attention_mask(
                q_len=L_step,
                kv_len=L_step,
                device=device,
                key_valid_mask=step_valid_mask,
                has_sink=False,
                q_doc_ids=step_doc_ids,
                k_doc_ids=step_doc_ids,
            )

            for layer_idx, layer in enumerate(self.layers):
                ck_full, cv_full = projected_full_kvs[layer_idx]
                step_kv = (ck_full[:, :, :L_step, :], cv_full[:, :, :L_step, :])
                x = layer(
                    x,
                    projected_main_kv=step_kv,
                    self_cache=None,
                    self_attention_mask=step_valid_mask,
                    cross_attn_mask=cross_mask,
                    document_ids=step_doc_ids,
                )

            x_norm = self.final_norm(x)

            step_w = self.config.mtp_step_decay ** (step - 1)
            weight_sum += step_w

            if self.use_clustered_head and self.clustered_head is not None:
                s_lm, s_cluster = self.clustered_head.compute_training_losses(
                    x=x_norm,
                    targets=step_targets,
                    softcap=self.config.final_logit_softcap,
                    chunk_size=self.config.chunked_ce_chunk_size,
                )
                weighted_lm_loss = weighted_lm_loss + step_w * s_lm
                weighted_cluster_loss = weighted_cluster_loss + step_w * s_cluster
            else:
                assert self.lm_head is not None
                s_lm = chunked_cross_entropy_loss(
                    hidden_states=x_norm,
                    weight=self.lm_head.weight,
                    targets=step_targets,
                    softcap=self.config.final_logit_softcap,
                    chunk_size=self.config.chunked_ce_chunk_size,
                )
                weighted_lm_loss = weighted_lm_loss + step_w * s_lm

            # Prepare recursive hidden state for step + 1
            if step < max_steps:
                cur_hidden = self.state_to_main(x_norm)

        mean_lm = weighted_lm_loss / weight_sum
        if self.use_clustered_head:
            mean_cluster: Optional[Tensor] = weighted_cluster_loss / weight_sum
            total_loss = mean_lm + self.config.mtp_cluster_loss_weight * mean_cluster
        else:
            mean_cluster = None
            total_loss = mean_lm

        return MTPTrainOutput(
            total_loss=total_loss,
            lm_loss=mean_lm,
            cluster_loss=mean_cluster,
            steps_computed=max_steps,
        )

    @torch.no_grad()
    def draft(
        self,
        last_hidden: Tensor,
        first_token: Tensor,
        main_last_kv: Tuple[Tensor, Tensor],
        draft_len: int = 4,
        main_key_valid_mask: Optional[Tensor] = None,
        temperature: float = 0.0,
        use_full_vocab_logits: bool = False,
    ) -> Tuple[Tensor, List[Tensor]]:
        """
        Autoregressively draft `draft_len` future tokens with:
          - Zero MTP prefill
          - Pre-projected cached Cross-Attention K/V (computed ONCE!)
          - Bounded local self-KV caches
          - Recursive hidden state recurrence matching `compute_unrolled_loss()`

        Args:
            last_hidden:           (B, 1, D_main) main model's last hidden state
            first_token:           (B, 1) token just emitted by main model
            main_last_kv:          (K, V) from main model's final global layer
            draft_len:             number of tokens to draft
            main_key_valid_mask:   optional (B, S) bool validity mask of main KV
            temperature:           0.0 for greedy; >0 for stochastic draft sampling
            use_full_vocab_logits: if True, returns full (B, 1, V) logits even when
                                   clustered head is enabled (required for exact
                                   stochastic rejection sampling)

        Returns:
            draft_tokens: (B, draft_len) long
            step_logits:  list of `draft_len` tensors of logits per step
        """
        B = first_token.shape[0]
        S = main_last_kv[0].shape[2]

        # Pre-project main KV ONCE before entering the draft loop
        projected_kvs = [layer.project_main_kv(main_last_kv) for layer in self.layers]

        # Bounded self-attention KV caches for the drafter
        self_caches = [
            LayerKVCache(
                is_global=layer.is_global,
                sliding_window=layer.sliding_window,
                spec_slack=0,
                quant_mode="none",
            )
            for layer in self.layers
        ]

        if main_key_valid_mask is not None:
            # (B, 1, 1, S)
            cross_mask: Optional[Tensor] = main_key_valid_mask.to(torch.bool)[:, None, None, :]
        else:
            cross_mask = None

        cur_token = first_token
        cur_hidden = last_hidden
        drafted: List[Tensor] = []
        step_logits: List[Tensor] = []

        for _ in range(draft_len):
            x = self._fuse_inputs(cur_hidden, cur_token)
            for idx, layer in enumerate(self.layers):
                x = layer(
                    x,
                    projected_main_kv=projected_kvs[idx],
                    self_cache=self_caches[idx],
                    self_attention_mask=None,
                    cross_attn_mask=cross_mask,
                )
            x_norm = self.final_norm(x)

            if self.use_clustered_head and self.clustered_head is not None and not use_full_vocab_logits:
                cand_logits, cand_ids = self.clustered_head.forward_candidates(
                    x_norm, softcap=self.config.final_logit_softcap
                )
                if temperature > 0.0:
                    probs = F.softmax(cand_logits.float() / temperature, dim=-1)
                    pick = torch.multinomial(probs.view(B, -1), num_samples=1).view(B, 1, 1)
                else:
                    pick = cand_logits.argmax(dim=-1, keepdim=True)
                next_tok = cand_ids.gather(-1, pick).squeeze(-1)  # (B, 1)
                step_logits.append(cand_logits)
            else:
                if self.use_clustered_head and self.clustered_head is not None:
                    logits = self.clustered_head.forward_full(
                        x_norm, softcap=self.config.final_logit_softcap
                    )
                else:
                    assert self.lm_head is not None
                    logits = apply_logit_softcap(
                        self.lm_head(x_norm), self.config.final_logit_softcap
                    )
                if temperature > 0.0:
                    probs = F.softmax(logits[:, -1, :].float() / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                else:
                    next_tok = logits.argmax(dim=-1)  # (B, 1)
                step_logits.append(logits)

            drafted.append(next_tok)
            cur_token = next_tok
            # Recursive state update aligned with unrolled training!
            cur_hidden = self.state_to_main(x_norm)

        return torch.cat(drafted, dim=1), step_logits
