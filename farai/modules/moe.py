"""
Vectorized Fine-Grained Sparse Mixture-of-Experts for Farai.

Upgrades over v1:
  - Fused 3D expert weight tensors `w_gate_up (E, D, 2*I)` and `w_down (E, I, D)`
    instead of 128 separate `nn.ModuleList` objects (384 `nn.Linear`s -> 2 tensors).
  - DeepSeek-V3 style Auxiliary-Loss-Free Load Balancing via dynamic `expert_bias`
    updated out-of-graph (`update_expert_bias()`), decoupled from gating weights.
  - Properly normalized top-1 Switch aux loss (`== 1.0` at uniform routing,
    fixing v1's K-times inflation bug!) + Router Z-Loss for bf16 stability.
  - Padding-aware routing (`token_mask`): padded tokens skip expert compute and
    do not pollute load-balance statistics.
  - Fast sorted-token grouped execution (auto-uses `torch._grouped_mm` on CUDA
    bf16/fp16 when eligible, and single fused GEMM per active expert on CPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import FaraiConfig


def _gated_act(gate_up: Tensor, activation: Literal["geglu", "swiglu"]) -> Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    if activation == "swiglu":
        return F.silu(gate) * up
    return F.gelu(gate, approximate="tanh") * up


class GatedFFN(nn.Module):
    """Fused-gate-up GeGLU / SwiGLU Feed-Forward Network (for shared expert & MTP)."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        activation: Literal["geglu", "swiglu"] = "geglu",
    ):
        super().__init__()
        self.activation = activation
        self.gate_up_proj = nn.Linear(dim, intermediate_dim * 2, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(_gated_act(self.gate_up_proj(x), self.activation))


@dataclass
class MoELayerStats:
    aux_loss: Tensor
    z_loss: Tensor
    load_max_ratio: Union[float, Tensor]
    active_expert_frac: Union[float, Tensor]
    routing_entropy: Union[float, Tensor]


class VectorizedSparseMoE(nn.Module):
    """
    Fused-3D-Tensor Sparse MoE with DeepSeek-V3 Aux-Loss-Free bias balancing,
    properly normalized Switch top-1 aux loss, router Z-loss, and shared expert.
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.dim = config.dim
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.intermediate_dim = config.moe_intermediate_dim
        self.activation: Literal["geglu", "swiglu"] = config.ffn_activation
        self.norm_topk_prob = config.norm_topk_prob
        self.router_scoring: Literal["softmax", "sigmoid"] = config.router_scoring
        self.use_aux_loss_free = config.use_aux_loss_free_balancing
        self.bias_update_rate = config.moe_bias_update_rate

        self.router = nn.Linear(config.dim, config.num_experts, bias=False)

        # Fused 3D expert tensors: (E, D, 2*I) and (E, I, D)
        self.w_gate_up = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.moe_intermediate_dim * 2)
        )
        self.w_down = nn.Parameter(
            torch.empty(config.num_experts, config.moe_intermediate_dim, config.dim)
        )

        # DeepSeek-V3 dynamic load-balancing bias (updated out-of-graph, no grad)
        self.register_buffer("expert_bias", torch.zeros(config.num_experts, dtype=torch.float32))
        self.register_buffer(
            "_accum_expert_counts",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_accum_tokens_buf",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        # Optional 3D expert LoRA hook (attached by `farai.peft`)
        self.lora_adapter: Optional[nn.Module] = None

        if config.num_shared_experts > 0:
            self.shared_expert: Optional[GatedFFN] = GatedFFN(
                config.dim,
                config.shared_intermediate_dim * config.num_shared_experts,
                activation=config.ffn_activation,
            )
        else:
            self.shared_expert = None

        self.reset_parameters(config.initializer_range)

    def reset_parameters(self, std: float = 0.02) -> None:
        nn.init.normal_(self.router.weight, mean=0.0, std=std * 0.5)
        nn.init.normal_(self.w_gate_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=std)

    @torch.no_grad()
    def reset_buffers(self) -> None:
        """Zero non-persistent routing accumulators after meta-device materialization."""
        if self._accum_expert_counts.device.type != "meta":
            self._accum_expert_counts.zero_()
        if self._accum_tokens_buf.device.type != "meta":
            self._accum_tokens_buf.zero_()

    @torch.no_grad()
    def reset_load_accumulators(self) -> None:
        """Clear accumulated routing counts without changing `expert_bias`."""
        self._accum_expert_counts.zero_()
        self._accum_tokens_buf.zero_()

    @torch.no_grad()
    def update_expert_bias(
        self,
        rate: Optional[float] = None,
        sync_distributed: bool = True,
    ) -> None:
        """
        Apply DeepSeek-V3 sign-based dynamic bias update from accumulated
        routing load since the previous update, then reset accumulators.
        Call once per optimizer step (after grad accumulation).

        When `torch.distributed` is initialized and `sync_distributed=True`,
        expert routing counts and token counts are all-reduced across all ranks
        so `expert_bias` stays bit-for-bit identical on every GPU!
        """
        if not self.use_aux_loss_free:
            return

        counts = self._accum_expert_counts
        tokens_buf = self._accum_tokens_buf
        if sync_distributed and dist.is_available() and dist.is_initialized():
            counts = counts.clone()
            tokens_buf = tokens_buf.clone()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(tokens_buf, op=dist.ReduceOp.SUM)

        total_tokens = int(tokens_buf.item())
        if total_tokens == 0:
            return
        gamma = self.bias_update_rate if rate is None else rate
        expected = (total_tokens * self.top_k) / float(self.num_experts)
        imbalance = expected - counts  # >0 if underloaded
        self.expert_bias.add_(gamma * torch.sign(imbalance))
        # Keep zero-mean bias to prevent drift
        self.expert_bias.sub_(self.expert_bias.mean())
        self._accum_expert_counts.zero_()
        self._accum_tokens_buf.zero_()

    def _dispatch_experts(
        self,
        x_valid: Tensor,
        topk_indices: Tensor,
        topk_weights: Tensor,
    ) -> Tensor:
        """
        Sort `(token, slot)` assignments by expert ID and execute fused GEMMs
        only for experts that actually received >= 1 token.
        """
        N, D = x_valid.shape
        K = topk_indices.shape[1]

        # Fast single-token decode path (avoids argsort/bincount overhead entirely)
        if N == 1 and not x_valid.is_cuda and self.lora_adapter is None:
            idx = topk_indices[0]  # (K,) distinct expert IDs
            gate_up = torch.einsum("d,kdi->ki", x_valid[0], self.w_gate_up[idx])
            hidden = _gated_act(gate_up, self.activation)
            e_out = torch.einsum("ki,kid->kd", hidden, self.w_down[idx])
            return (e_out * topk_weights[0].unsqueeze(-1)).sum(dim=0, keepdim=True)

        flat_experts = topk_indices.reshape(-1)  # (N*K,)
        flat_weights = topk_weights.reshape(-1, 1)  # (N*K, 1)
        flat_tokens = (
            torch.arange(N, device=x_valid.device).unsqueeze(1).expand(N, K).reshape(-1)
        )

        # Sort assignments by expert_id -> contiguous slices per expert
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        x_sorted = x_valid[sorted_tokens]  # (N*K, D)

        # Fast path: torch._grouped_mm on CUDA with bf16/fp16
        use_grouped_mm = (
            hasattr(torch, "_grouped_mm")
            and x_valid.is_cuda
            and x_valid.dtype in (torch.bfloat16, torch.float16)
        )
        if use_grouped_mm:
            offs = counts.cumsum(dim=0).to(torch.int32)
            gate_up = torch._grouped_mm(x_sorted, self.w_gate_up.to(x_sorted.dtype), offs=offs)
            if self.lora_adapter is not None:
                gate_up = gate_up + self.lora_adapter.delta_gate_up(x_sorted, sorted_experts)
            hidden = _gated_act(gate_up, self.activation)
            expert_out = torch._grouped_mm(hidden, self.w_down.to(hidden.dtype), offs=offs)
            if self.lora_adapter is not None:
                expert_out = expert_out + self.lora_adapter.delta_down(hidden, sorted_experts)
        else:
            # Contiguous active-expert fused GEMM (zero empty-expert iterations)
            expert_out = torch.empty_like(x_sorted)
            active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
            ends = counts.cumsum(dim=0)
            starts = ends - counts
            active_list = active_ids.tolist()
            starts_list = starts[active_ids].tolist()
            ends_list = ends[active_ids].tolist()
            for e_id, s, e in zip(active_list, starts_list, ends_list):
                inp = x_sorted[s:e]
                gate_up = inp @ self.w_gate_up[e_id]
                if self.lora_adapter is not None:
                    gate_up = gate_up + self.lora_adapter.delta_gate_up_single(inp, e_id)
                hidden = _gated_act(gate_up, self.activation)
                e_res = hidden @ self.w_down[e_id]
                if self.lora_adapter is not None:
                    e_res = e_res + self.lora_adapter.delta_down_single(hidden, e_id)
                expert_out[s:e] = e_res

        weighted_out = (expert_out * sorted_weights.to(expert_out.dtype)).to(x_valid.dtype)
        routed_out = torch.zeros((N, D), dtype=x_valid.dtype, device=x_valid.device)
        routed_out.index_add_(0, sorted_tokens, weighted_out)
        return routed_out

    def forward(
        self,
        x: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, MoELayerStats]:
        """
        Args:
            x:          (B, T, D)
            token_mask: optional (B, T) bool mask (`True` = valid, `False` = pad)
        """
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)

        if token_mask is not None:
            valid_flat = token_mask.reshape(-1).to(torch.bool)
            if not valid_flat.any():
                zero_scalar = torch.zeros((), device=x.device, dtype=torch.float32)
                return torch.zeros_like(x), MoELayerStats(zero_scalar, zero_scalar, 0.0, 0.0, 0.0)
            x_valid = x_flat[valid_flat]
        else:
            valid_flat = None
            x_valid = x_flat

        num_valid = x_valid.shape[0]
        router_logits = self.router(x_valid).float()  # (N_v, E)

        # Router Z-Loss: mean(logsumexp(logits)^2) prevents logit drift in bf16
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()

        # Softmax probabilities for aux-loss & entropy telemetry
        softmax_probs = F.softmax(router_logits, dim=-1)  # (N_v, E)

        if self.router_scoring == "sigmoid":
            base_scores = torch.sigmoid(router_logits)
        else:
            base_scores = softmax_probs

        # Dynamic bias affects expert *selection* only; gating weights stay unbiased
        select_scores = (
            base_scores + self.expert_bias.unsqueeze(0)
            if self.use_aux_loss_free
            else base_scores
        )
        _, topk_indices = torch.topk(select_scores, self.top_k, dim=-1)  # (N_v, K)
        topk_weights = base_scores.gather(dim=-1, index=topk_indices)

        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)
        topk_weights = topk_weights.to(x.dtype)

        # Properly normalized top-1 Switch aux loss: E * sum_e(f_e * P_e) == 1.0 at uniform!
        top1_idx = topk_indices[:, 0]
        top1_counts = torch.bincount(top1_idx, minlength=self.num_experts).float()
        f_top1 = top1_counts / float(num_valid)  # sum(f_top1) == 1.0
        p_mean = softmax_probs.mean(dim=0)  # sum(p_mean) == 1.0
        aux_loss = float(self.num_experts) * torch.sum(f_top1 * p_mean)

        # Track full top-k counts for aux-loss-free bias update & telemetry
        with torch.no_grad():
            topk_counts = torch.bincount(
                topk_indices.reshape(-1), minlength=self.num_experts
            ).float()
            if self.training and self.use_aux_loss_free:
                self._accum_expert_counts.add_(topk_counts)
                self._accum_tokens_buf.add_(num_valid)
            expected = max(1e-6, (num_valid * self.top_k) / float(self.num_experts))
            ent = -(softmax_probs * (softmax_probs.clamp(min=1e-9)).log()).sum(dim=-1).mean()
            is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
            if is_compiling:
                load_max_ratio: Union[float, Tensor] = topk_counts.max() / expected
                active_frac: Union[float, Tensor] = (topk_counts > 0).float().mean()
                routing_entropy: Union[float, Tensor] = ent
            else:
                load_max_ratio = float((topk_counts.max() / expected).item())
                active_frac = float((topk_counts > 0).float().mean().item())
                routing_entropy = float(ent.item())

        routed_valid = self._dispatch_experts(x_valid, topk_indices, topk_weights)

        if valid_flat is not None:
            routed_full = torch.zeros_like(x_flat)
            routed_full[valid_flat] = routed_valid
            out = routed_full.view(B, T, D)
        else:
            out = routed_valid.view(B, T, D)

        if self.shared_expert is not None:
            shared_out = self.shared_expert(x)
            if token_mask is not None:
                shared_out = shared_out * token_mask.unsqueeze(-1).to(shared_out.dtype)
            out = out + shared_out

        stats = MoELayerStats(
            aux_loss=aux_loss,
            z_loss=z_loss,
            load_max_ratio=load_max_ratio,
            active_expert_frac=active_frac,
            routing_entropy=routing_entropy,
        )
        return out, stats
