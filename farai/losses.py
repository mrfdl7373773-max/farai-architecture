"""
Memory-efficient training losses for Farai (leaf module, zero cycles):
  - chunked_cross_entropy_loss: computes exact cross-entropy + fp32 logit softcap
    without materializing a full (B*T, 262_144) fp32 logit tensor.
  - cluster_routing_loss: explicit supervision for ClusteredVocabHead's router.
  - gather_per_token_logprobs: exact per-token log-probabilities for GRPO / RLVR.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .modules.norm import apply_logit_softcap


def chunked_cross_entropy_loss(
    hidden_states: Tensor,
    weight: Tensor,
    targets: Tensor,
    softcap: Optional[float] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> Tensor:
    """
    Compute exact mean cross-entropy loss over valid (non-ignored) positions
    by projecting `hidden_states` in chunks of `chunk_size` tokens.
    """
    D = hidden_states.shape[-1]
    h_flat = hidden_states.reshape(-1, D)
    t_flat = targets.reshape(-1)

    valid_mask = t_flat != ignore_index
    step = max(1, int(chunk_size))

    # Under torch.compile, avoid `.item()` and dynamic boolean compaction graph breaks
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if is_compiling:
        N = h_flat.shape[0]
        total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
        for start in range(0, N, step):
            end = min(start + step, N)
            logits_chunk = F.linear(h_flat[start:end], weight)
            logits_chunk = apply_logit_softcap(logits_chunk, softcap).float()
            total_loss = total_loss + F.cross_entropy(
                logits_chunk,
                t_flat[start:end],
                ignore_index=ignore_index,
                reduction="sum",
            )
        denom = valid_mask.sum().clamp(min=1).float()
        return total_loss / denom

    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return (h_flat.sum() * 0.0).float()

    h_valid = h_flat[valid_mask]
    t_valid = t_flat[valid_mask]

    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, num_valid, step):
        end = min(start + step, num_valid)
        logits_chunk = F.linear(h_valid[start:end], weight)
        logits_chunk = apply_logit_softcap(logits_chunk, softcap).float()
        total_loss = total_loss + F.cross_entropy(
            logits_chunk, t_valid[start:end], reduction="sum"
        )

    return total_loss / float(num_valid)


def cluster_routing_loss(
    cluster_logits: Tensor,
    targets: Tensor,
    cluster_size: int,
    ignore_index: int = -100,
) -> Tensor:
    """
    Supervise `TrainedClusteredVocabHead.cluster_proj` to route hidden states
    toward the true token's cluster ID (`target_id // cluster_size`).
    """
    flat_logits = cluster_logits.reshape(-1, cluster_logits.shape[-1]).float()
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if is_compiling:
        safe_targets = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
        target_clusters = torch.div(safe_targets, cluster_size, rounding_mode="floor")
        target_clusters = torch.where(valid, target_clusters, torch.full_like(target_clusters, ignore_index))
        loss_sum = F.cross_entropy(
            flat_logits, target_clusters, ignore_index=ignore_index, reduction="sum"
        )
        return loss_sum / valid.sum().clamp(min=1).float()

    if not valid.any():
        return (flat_logits.sum() * 0.0).float()

    target_clusters = torch.div(
        flat_targets[valid], cluster_size, rounding_mode="floor"
    )
    return F.cross_entropy(flat_logits[valid], target_clusters)


def gather_per_token_logprobs(
    logits: Tensor,
    token_ids: Tensor,
    softcap: Optional[float] = None,
) -> Tensor:
    """Compute exact log p(token_ids | logits) in float32 for RL / GRPO updates."""
    logits_fp32 = apply_logit_softcap(logits, softcap).float()
    log_probs = F.log_softmax(logits_fp32, dim=-1)
    return log_probs.gather(dim=-1, index=token_ids.clamp(min=0).unsqueeze(-1)).squeeze(-1)
