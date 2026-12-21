"""
Production Evaluation Engine for Farai:
  - Exact token-weighted Negative Log-Likelihood (NLL) & Perplexity (PPL)
  - Bits-Per-Byte (BPB) when `bytes_per_token` or a tokenizer is provided
  - Next-token Top-1 Accuracy & optional MTP Draft Top-1 Accuracy
  - MoE routing health telemetry & evaluation throughput (`tokens_per_sec`)
  - Automatic multi-GPU `all_reduce` aggregation across DDP / FSDP ranks
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..losses import chunked_cross_entropy_loss
from ..modules.norm import apply_logit_softcap
from ..tokenizer import wrap_tokenizer
from ..training.distributed import all_reduce_sum, move_batch_to_device, unwrap_model


@dataclass
class EvalMetrics:
    loss: float
    lm_loss: float
    perplexity: float
    bits_per_byte: Optional[float]
    token_accuracy: Optional[float]
    mtp_loss: Optional[float]
    aux_loss: float
    z_loss: float
    load_max_ratio: float
    active_expert_frac: float
    routing_entropy: float
    num_tokens: int
    num_batches: int
    elapsed_sec: float
    tokens_per_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    dataloader: Iterable[Dict[str, Any]],
    max_batches: Optional[int] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    compute_accuracy: bool = True,
    tokenizer: Optional[Any] = None,
    bytes_per_token: Optional[float] = None,
    ignore_index: int = -100,
    device: Optional[torch.device] = None,
) -> EvalMetrics:
    """
    Evaluate exact token-weighted NLL, Perplexity, optional Bits-Per-Byte,
    top-1 accuracy, and MoE balance across `dataloader` (DDP/FSDP aware).
    """
    was_training = model.training
    model.eval()
    raw_model = unwrap_model(model)
    dev = device or next(model.parameters()).device
    dev_type = dev.type

    adapter = wrap_tokenizer(tokenizer) if tokenizer is not None else None

    sum_nll = 0.0
    sum_total_loss_w = 0.0
    sum_mtp_w = 0.0
    sum_mtp_tokens = 0
    sum_aux = 0.0
    sum_z = 0.0
    sum_load_max = 0.0
    sum_active_frac = 0.0
    sum_entropy = 0.0
    total_tokens = 0
    total_correct = 0
    total_bytes = 0
    num_batches = 0

    t0 = time.perf_counter()
    for batch_idx, raw_batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, dev)
        targets = batch.get("targets")
        if targets is None:
            raise ValueError("Evaluation batches must include `targets`.")

        with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                use_cache=False,
                return_logits=compute_accuracy,
                **batch,
            )

        # Compute exact valid token count on possibly multimodal-spliced targets
        eff_targets = targets
        if out.logits is not None and out.logits.shape[1] != targets.shape[1]:
            # Multimodal splicing expanded sequence length; out.lm_loss already averaged over valid tokens
            # Recover valid count cleanly from original text targets
            valid_mask = targets != ignore_index
            n_valid = int(valid_mask.sum().item())
        else:
            valid_mask = eff_targets != ignore_index
            n_valid = int(valid_mask.sum().item())

        if n_valid > 0 and out.lm_loss is not None:
            lm_val = float(out.lm_loss.detach().float().item())
            sum_nll += lm_val * n_valid
            sum_total_loss_w += float(out.loss.detach().float().item()) * n_valid
            total_tokens += n_valid

            if out.mtp_loss is not None:
                sum_mtp_w += float(out.mtp_loss.detach().float().item()) * n_valid
                sum_mtp_tokens += n_valid

            if compute_accuracy and out.logits is not None and out.logits.shape[1] == targets.shape[1]:
                preds = out.logits.argmax(dim=-1)
                total_correct += int(((preds == targets) & valid_mask).sum().item())

            if adapter is not None:
                valid_ids = targets[valid_mask].detach().cpu().tolist()
                if valid_ids:
                    total_bytes += len(adapter.decode(valid_ids).encode("utf-8"))

        if out.aux_loss is not None:
            sum_aux += float(out.aux_loss.detach().float().item())
        if out.z_loss is not None:
            sum_z += float(out.z_loss.detach().float().item())
        if out.moe_metrics:
            sum_load_max += float(out.moe_metrics.get("load_max_ratio", 0.0))
            sum_active_frac += float(out.moe_metrics.get("active_expert_frac", 0.0))
            sum_entropy += float(out.moe_metrics.get("routing_entropy", 0.0))
        num_batches += 1

    elapsed = max(1e-6, time.perf_counter() - t0)

    # All-reduce exact sums across distributed ranks
    g_nll = all_reduce_sum(sum_nll, device=dev)
    g_loss_w = all_reduce_sum(sum_total_loss_w, device=dev)
    g_tokens = int(round(all_reduce_sum(total_tokens, device=dev)))
    g_correct = int(round(all_reduce_sum(total_correct, device=dev)))
    g_bytes = int(round(all_reduce_sum(total_bytes, device=dev)))
    g_mtp_w = all_reduce_sum(sum_mtp_w, device=dev)
    g_mtp_toks = int(round(all_reduce_sum(sum_mtp_tokens, device=dev)))
    g_batches = max(1, int(round(all_reduce_sum(num_batches, device=dev))))

    mean_lm = g_nll / float(max(1, g_tokens))
    mean_loss = g_loss_w / float(max(1, g_tokens))
    ppl = math.exp(min(mean_lm, 50.0))

    bpb: Optional[float] = None
    if g_bytes > 0:
        bpb = (g_nll / math.log(2.0)) / float(g_bytes)
    elif bytes_per_token is not None and bytes_per_token > 0:
        bpb = (mean_lm / math.log(2.0)) / float(bytes_per_token)

    tok_acc = (g_correct / float(g_tokens)) if (compute_accuracy and g_tokens > 0) else None
    mean_mtp = (g_mtp_w / float(g_mtp_toks)) if g_mtp_toks > 0 else None

    if was_training:
        model.train()

    _ = raw_model
    return EvalMetrics(
        loss=mean_loss,
        lm_loss=mean_lm,
        perplexity=ppl,
        bits_per_byte=bpb,
        token_accuracy=tok_acc,
        mtp_loss=mean_mtp,
        aux_loss=all_reduce_sum(sum_aux, device=dev) / float(g_batches),
        z_loss=all_reduce_sum(sum_z, device=dev) / float(g_batches),
        load_max_ratio=all_reduce_sum(sum_load_max, device=dev) / float(g_batches),
        active_expert_frac=all_reduce_sum(sum_active_frac, device=dev) / float(g_batches),
        routing_entropy=all_reduce_sum(sum_entropy, device=dev) / float(g_batches),
        num_tokens=g_tokens,
        num_batches=g_batches,
        elapsed_sec=elapsed,
        tokens_per_sec=g_tokens / elapsed,
    )
