"""
Zero-Dependency Weight-Only Post-Training Quantization (INT8 & INT4) for Farai.

Supports quantizing BOTH:
  - Standard `nn.Linear` projections (`QuantizedLinear`)
  - Fused 3D Sparse MoE expert tensors `w_gate_up (E, D, 2I)` and
    `w_down (E, I, D)` (`QuantizedSparseMoE`) — critical because ~90% of
    parameters in Farai 32B/120B live inside MoE experts!

Modes:
  - `bits=8`: symmetric per-channel INT8 quantization (~2x smaller than bf16,
    ~4x smaller than fp32, near-lossless cosine similarity > 0.999)
  - `bits=4`: symmetric group-wise INT4 packed 2-values-per-uint8 (~3.5-4x
    smaller than bf16, ~7-8x smaller than fp32!)
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .modules.moe import MoELayerStats, VectorizedSparseMoE, _gated_act


def _quantize_int8_per_row(w: Tensor) -> Tuple[Tensor, Tensor]:
    """Quantize `(..., K)` tensor symmetrically along the last dimension into int8."""
    w_fp32 = w.detach().float()
    scale = w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 127.0
    q = torch.round(w_fp32 / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def _dequantize_int8_per_row(q: Tensor, scale: Tensor, dtype: torch.dtype) -> Tensor:
    return (q.float() * scale.float()).to(dtype)


def _quantize_int4_grouped(w: Tensor, group_size: int = 64) -> Tuple[Tensor, Tensor, int]:
    """
    Symmetric group-wise signed INT4 ([-7, 7], stored offset by +8 in uint8,
    2 nibbles packed per byte) along the last dimension.
    """
    orig_last = w.shape[-1]
    lead_shape = w.shape[:-1]
    g = max(2, min(int(group_size), orig_last))
    if g % 2 != 0:
        g += 1
    pad = (g - orig_last % g) % g
    w_fp32 = w.detach().float()
    if pad > 0:
        w_fp32 = F.pad(w_fp32, (0, pad))
    padded_last = w_fp32.shape[-1]
    num_groups = padded_last // g

    grouped = w_fp32.view(*lead_shape, num_groups, g)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 7.0
    q_signed = torch.round(grouped / scale).clamp(-7, 7).to(torch.int16)
    q_u4 = (q_signed + 8).to(torch.uint8)  # [1..15]

    # Pack adjacent pairs along group dimension into 1 uint8 byte
    low = q_u4[..., 0::2]
    high = q_u4[..., 1::2]
    packed = (low | (high << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous(), orig_last


def _dequantize_int4_grouped(
    packed: Tensor,
    scale: Tensor,
    orig_last: int,
    dtype: torch.dtype,
) -> Tensor:
    lead_shape = packed.shape[:-2]
    num_groups, half_g = packed.shape[-2], packed.shape[-1]
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([low, high], dim=-1).reshape(*lead_shape, num_groups, half_g * 2)
    deq = unpacked.float() * scale.float().unsqueeze(-1)
    return deq.reshape(*lead_shape, num_groups * half_g * 2)[..., :orig_last].to(dtype)


class QuantizedLinear(nn.Module):
    """Weight-only INT8 / INT4 quantized replacement for `nn.Linear`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: Literal[4, 8] = 8,
        group_size: int = 64,
        has_bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.register_buffer("qweight", torch.empty(0, dtype=torch.int8))
        self.register_buffer("scales", torch.empty(0, dtype=torch.float16))
        if has_bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: Literal[4, 8] = 8,
        group_size: int = 64,
    ) -> "QuantizedLinear":
        qmod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bits=bits,
            group_size=group_size,
            has_bias=(linear.bias is not None),
        )
        if bits == 8:
            qw, sc = _quantize_int8_per_row(linear.weight)
        elif bits == 4:
            qw, sc, _ = _quantize_int4_grouped(linear.weight, group_size=group_size)
        else:
            raise ValueError(f"Unsupported bits={bits}; expected 4 or 8.")
        qmod.qweight = qw
        qmod.scales = sc
        if linear.bias is not None and qmod.bias is not None:
            qmod.bias.copy_(linear.bias.detach())
        return qmod

    def dequantize_weight(self, dtype: torch.dtype) -> Tensor:
        if self.bits == 8:
            return _dequantize_int8_per_row(self.qweight, self.scales, dtype)
        return _dequantize_int4_grouped(self.qweight, self.scales, self.in_features, dtype)

    def forward(self, x: Tensor) -> Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class QuantizedSparseMoE(nn.Module):
    """
    Weight-only INT8 / INT4 quantized `VectorizedSparseMoE`: dequantizes ONLY
    the active experts touched by the current batch!
    """

    def __init__(
        self,
        moe: VectorizedSparseMoE,
        bits: Literal[4, 8] = 8,
        group_size: int = 64,
    ):
        super().__init__()
        self.dim = moe.dim
        self.num_experts = moe.num_experts
        self.top_k = moe.top_k
        self.intermediate_dim = moe.intermediate_dim
        self.activation = moe.activation
        self.norm_topk_prob = moe.norm_topk_prob
        self.router_scoring = moe.router_scoring
        self.use_aux_loss_free = moe.use_aux_loss_free
        self.bias_update_rate = moe.bias_update_rate
        self.bits = int(bits)
        self.group_size = int(group_size)

        # Keep router in full precision (tiny & accuracy-critical)
        self.router = moe.router
        self.register_buffer("expert_bias", moe.expert_bias.detach().clone())

        # Quantize shared expert if present
        if moe.shared_expert is not None:
            self.shared_expert: Optional[nn.Module] = moe.shared_expert
            self.shared_expert.gate_up_proj = QuantizedLinear.from_linear(
                moe.shared_expert.gate_up_proj, bits=bits, group_size=group_size
            )  # type: ignore[assignment]
            self.shared_expert.down_proj = QuantizedLinear.from_linear(
                moe.shared_expert.down_proj, bits=bits, group_size=group_size
            )  # type: ignore[assignment]
        else:
            self.shared_expert = None

        # Quantize fused 3D expert tensors along last dim
        if bits == 8:
            q_gu, s_gu = _quantize_int8_per_row(moe.w_gate_up)
            q_dn, s_dn = _quantize_int8_per_row(moe.w_down)
        elif bits == 4:
            q_gu, s_gu, _ = _quantize_int4_grouped(moe.w_gate_up, group_size=group_size)
            q_dn, s_dn, _ = _quantize_int4_grouped(moe.w_down, group_size=group_size)
        else:
            raise ValueError(f"Unsupported bits={bits}; expected 4 or 8.")

        self.register_buffer("q_gate_up", q_gu)
        self.register_buffer("s_gate_up", s_gu)
        self.register_buffer("q_down", q_dn)
        self.register_buffer("s_down", s_dn)

    def _dequant_expert(self, expert_id: int, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        if self.bits == 8:
            w_gu = _dequantize_int8_per_row(self.q_gate_up[expert_id], self.s_gate_up[expert_id], dtype)
            w_dn = _dequantize_int8_per_row(self.q_down[expert_id], self.s_down[expert_id], dtype)
        else:
            w_gu = _dequantize_int4_grouped(
                self.q_gate_up[expert_id], self.s_gate_up[expert_id], self.intermediate_dim * 2, dtype
            )
            w_dn = _dequantize_int4_grouped(
                self.q_down[expert_id], self.s_down[expert_id], self.dim, dtype
            )
        return w_gu, w_dn

    @torch.no_grad()
    def update_expert_bias(self, rate: Optional[float] = None, sync_distributed: bool = True) -> None:
        pass

    def forward(
        self,
        x: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, MoELayerStats]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        if token_mask is not None:
            valid_flat = token_mask.reshape(-1).to(torch.bool)
            if not valid_flat.any():
                z = torch.zeros((), device=x.device, dtype=torch.float32)
                return torch.zeros_like(x), MoELayerStats(z, z, 0.0, 0.0, 0.0)
            x_valid = x_flat[valid_flat]
        else:
            valid_flat = None
            x_valid = x_flat

        N = x_valid.shape[0]
        router_logits = self.router(x_valid).float()
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        softmax_probs = F.softmax(router_logits, dim=-1)
        base_scores = torch.sigmoid(router_logits) if self.router_scoring == "sigmoid" else softmax_probs
        select_scores = base_scores + self.expert_bias.unsqueeze(0) if self.use_aux_loss_free else base_scores

        _, topk_indices = torch.topk(select_scores, self.top_k, dim=-1)
        topk_weights = base_scores.gather(dim=-1, index=topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)
        topk_weights = topk_weights.to(x.dtype)

        top1_counts = torch.bincount(topk_indices[:, 0], minlength=self.num_experts).float()
        aux_loss = float(self.num_experts) * torch.sum((top1_counts / float(N)) * softmax_probs.mean(dim=0))

        flat_experts = topk_indices.reshape(-1)
        flat_weights = topk_weights.reshape(-1, 1)
        flat_tokens = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]
        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        x_sorted = x_valid[sorted_tokens]

        expert_out = torch.empty_like(x_sorted)
        active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
        ends = counts.cumsum(dim=0)
        starts = ends - counts
        for e_id, s, e in zip(active_ids.tolist(), starts[active_ids].tolist(), ends[active_ids].tolist()):
            w_gu, w_dn = self._dequant_expert(e_id, x.dtype)
            hidden = _gated_act(x_sorted[s:e] @ w_gu, self.activation)
            expert_out[s:e] = hidden @ w_dn

        routed_valid = torch.zeros((N, D), dtype=x.dtype, device=x.device)
        routed_valid.index_add_(0, sorted_tokens, expert_out * sorted_weights)

        if valid_flat is not None:
            full = torch.zeros_like(x_flat)
            full[valid_flat] = routed_valid
            out = full.view(B, T, D)
        else:
            out = routed_valid.view(B, T, D)

        if self.shared_expert is not None:
            shared = self.shared_expert(x)
            if token_mask is not None:
                shared = shared * token_mask.unsqueeze(-1).to(shared.dtype)
            out = out + shared

        expected = max(1e-6, (N * self.top_k) / float(self.num_experts))
        topk_counts = counts.float()
        ent = -(softmax_probs * softmax_probs.clamp(min=1e-9).log()).sum(dim=-1).mean()
        return out, MoELayerStats(
            aux_loss=aux_loss,
            z_loss=z_loss,
            load_max_ratio=float((topk_counts.max() / expected).item()),
            active_expert_frac=float((topk_counts > 0).float().mean().item()),
            routing_entropy=float(ent.item()),
        )


def model_weight_bytes(model: nn.Module) -> int:
    """Measure exact bytes occupied by all unique parameters and persistent buffers."""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    bits: Literal[4, 8] = 8,
    group_size: int = 64,
    quantize_moe: bool = True,
    skip_modules: Tuple[str, ...] = ("lm_head", "router", "reasoning_heads"),
) -> nn.Module:
    """
    In-place Weight-Only Post-Training Quantization (`bits=8` or `bits=4`)
    for inference memory reduction on both `nn.Linear` and `VectorizedSparseMoE`.
    """
    # 1. Replace VectorizedSparseMoE first so router stays unquantized & shared expert is handled
    if quantize_moe:
        moe_swaps = []
        for parent_name, parent in model.named_modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, VectorizedSparseMoE):
                    moe_swaps.append(
                        (parent, child_name, QuantizedSparseMoE(child, bits=bits, group_size=group_size))
                    )
        for parent, cname, qmoe in moe_swaps:
            setattr(parent, cname, qmoe)

    # 2. Replace remaining nn.Linear modules (skipping lm_head / router / reasoning_heads)
    lin_swaps = []
    for parent_name, parent in model.named_modules():
        if isinstance(parent, (QuantizedLinear, QuantizedSparseMoE)):
            continue
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear):
                if any(s == child_name or s in full.split(".") for s in skip_modules):
                    continue
                lin_swaps.append(
                    (parent, child_name, QuantizedLinear.from_linear(child, bits=bits, group_size=group_size))
                )
    for parent, cname, qlin in lin_swaps:
        setattr(parent, cname, qlin)

    return model
