"""
Native Parameter-Efficient Fine-Tuning (LoRA, DoRA, rsLoRA, & 3D MoE Expert LoRA)
for Farai — zero external dependencies!

Unlike generic PEFT wrappers that only patch `nn.Linear`, Farai's PEFT engine
natively adapts BOTH:
  1. Standard `nn.Linear` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
     shared expert `gate_up_proj`/`down_proj`, multimodal stems, MTP projections)
     with optional **DoRA** (Weight-Decomposed Low-Rank Adaptation) and **rsLoRA**.
  2. Farai's fused 3D Sparse MoE tensors `w_gate_up (E, D, 2I)` and
     `w_down (E, I, D)` via `LoRAMoEAdapter` — giving every expert its own
     low-rank update with exact lossless `merge_lora()` / `unmerge_lora()` and
     compact adapter-only `.safetensors` export!
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..io import has_safetensors, load_state_dict_from_dir, save_state_dict
from ..modules.moe import VectorizedSparseMoE


@dataclass
class LoraConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    )
    adapt_moe_experts: bool = False  # Enable 3D per-expert LoRA on VectorizedSparseMoE!
    moe_r: Optional[int] = None  # Defaults to `r` when adapt_moe_experts=True
    use_dora: bool = False  # Weight-Decomposed Low-Rank Adaptation (ICML 2024)
    use_rslora: bool = False  # Rank-Stabilized LoRA scaling: alpha / sqrt(r)
    train_norms: bool = False  # Optionally keep RMSNorm / AttnRes weights trainable
    train_embeddings: bool = False
    modules_to_save: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"LoRA rank `r` must be > 0, got {self.r}")
        if isinstance(self.target_modules, list):
            self.target_modules = tuple(self.target_modules)
        if isinstance(self.modules_to_save, list):
            self.modules_to_save = tuple(self.modules_to_save)

    @property
    def scaling(self) -> float:
        return self.alpha / (math.sqrt(self.r) if self.use_rslora else float(self.r))

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        d["modules_to_save"] = list(self.modules_to_save)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "LoraConfig":
        return cls(**data)  # type: ignore[arg-type]


class LoRALinear(nn.Module):
    """
    Drop-in LoRA / DoRA / rsLoRA wrapper around an existing `nn.Linear`.
    Supports exact lossless `merge()` and `unmerge()` for zero-overhead inference.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        use_rslora: bool = False,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.use_dora = bool(use_dora)
        self.use_rslora = bool(use_rslora)
        self.scaling = self.alpha / (math.sqrt(self.r) if self.use_rslora else float(self.r))
        self.merged = False
        self._unmerged_weight_backup: Optional[Tensor] = None

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # Freeze base weights
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        if self.use_dora:
            with torch.no_grad():
                mag = self.base_layer.weight.float().norm(p=2, dim=1)
            self.dora_magnitude = nn.Parameter(mag.to(device=device, dtype=dtype))
        else:
            self.register_parameter("dora_magnitude", None)

    @property
    def weight(self) -> Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[Tensor]:
        return self.base_layer.bias

    def _effective_dora_weight(self) -> Tensor:
        w = self.base_layer.weight
        delta = (self.lora_B @ self.lora_A) * self.scaling
        w_eff = (w + delta).float()
        col_norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        assert self.dora_magnitude is not None
        scaled = (self.dora_magnitude.float().unsqueeze(1) / col_norm) * w_eff
        return scaled.to(w.dtype)

    def forward(self, x: Tensor) -> Tensor:
        if self.merged:
            return self.base_layer(x)

        if self.use_dora:
            w_eff = self._effective_dora_weight()
            return F.linear(x, w_eff, self.base_layer.bias)

        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        if self.use_dora:
            self._unmerged_weight_backup = self.base_layer.weight.detach().clone()
            self.base_layer.weight.copy_(self._effective_dora_weight())
        else:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.add_(delta.to(self.base_layer.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        if self.use_dora:
            if self._unmerged_weight_backup is None:
                raise RuntimeError("Cannot unmerge DoRA layer without backup weight.")
            self.base_layer.weight.copy_(self._unmerged_weight_backup)
            self._unmerged_weight_backup = None
        else:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.sub_(delta.to(self.base_layer.weight.dtype))
        self.merged = False


class LoRAMoEAdapter(nn.Module):
    """
    Native 3D Expert-Aware LoRA attached directly to `VectorizedSparseMoE`'s
    fused `(E, D, 2I)` and `(E, I, D)` weight tensors.
    """

    def __init__(
        self,
        moe: VectorizedSparseMoE,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
    ):
        super().__init__()
        self.num_experts = moe.num_experts
        self.dim = moe.dim
        self.intermediate_dim = moe.intermediate_dim
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / (math.sqrt(self.r) if use_rslora else float(self.r))
        self.merged = False
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        device = moe.w_gate_up.device
        dtype = moe.w_gate_up.dtype

        self.gate_up_A = nn.Parameter(
            torch.empty((self.num_experts, self.dim, self.r), device=device, dtype=dtype)
        )
        self.gate_up_B = nn.Parameter(
            torch.zeros((self.num_experts, self.r, self.intermediate_dim * 2), device=device, dtype=dtype)
        )
        self.down_A = nn.Parameter(
            torch.empty((self.num_experts, self.intermediate_dim, self.r), device=device, dtype=dtype)
        )
        self.down_B = nn.Parameter(
            torch.zeros((self.num_experts, self.r, self.dim), device=device, dtype=dtype)
        )

        # Kaiming-like init per expert
        nn.init.normal_(self.gate_up_A, mean=0.0, std=1.0 / math.sqrt(self.dim))
        nn.init.normal_(self.down_A, mean=0.0, std=1.0 / math.sqrt(self.intermediate_dim))

    def delta_gate_up_single(self, inp: Tensor, expert_id: int) -> Tensor:
        if self.merged:
            return torch.zeros(
                (inp.shape[0], self.intermediate_dim * 2), dtype=inp.dtype, device=inp.device
            )
        h = self.dropout(inp) @ self.gate_up_A[expert_id]
        return (h @ self.gate_up_B[expert_id]) * self.scaling

    def delta_down_single(self, hidden: Tensor, expert_id: int) -> Tensor:
        if self.merged:
            return torch.zeros((hidden.shape[0], self.dim), dtype=hidden.dtype, device=hidden.device)
        h = self.dropout(hidden) @ self.down_A[expert_id]
        return (h @ self.down_B[expert_id]) * self.scaling

    def delta_gate_up(self, x_sorted: Tensor, sorted_experts: Tensor) -> Tensor:
        if self.merged:
            return torch.zeros(
                (x_sorted.shape[0], self.intermediate_dim * 2),
                dtype=x_sorted.dtype,
                device=x_sorted.device,
            )
        dt = x_sorted.dtype
        h = torch.einsum("nd,ndr->nr", self.dropout(x_sorted), self.gate_up_A[sorted_experts].to(dt))
        return torch.einsum("nr,nro->no", h, self.gate_up_B[sorted_experts].to(dt)) * self.scaling

    def delta_down(self, hidden_sorted: Tensor, sorted_experts: Tensor) -> Tensor:
        if self.merged:
            return torch.zeros(
                (hidden_sorted.shape[0], self.dim),
                dtype=hidden_sorted.dtype,
                device=hidden_sorted.device,
            )
        dt = hidden_sorted.dtype
        h = torch.einsum("ni,nir->nr", self.dropout(hidden_sorted), self.down_A[sorted_experts].to(dt))
        return torch.einsum("nr,nrd->nd", h, self.down_B[sorted_experts].to(dt)) * self.scaling

    @torch.no_grad()
    def merge_into(self, moe: VectorizedSparseMoE) -> None:
        if self.merged:
            return
        d_gu = torch.bmm(self.gate_up_A, self.gate_up_B) * self.scaling
        d_dn = torch.bmm(self.down_A, self.down_B) * self.scaling
        moe.w_gate_up.add_(d_gu.to(moe.w_gate_up.dtype))
        moe.w_down.add_(d_dn.to(moe.w_down.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge_from(self, moe: VectorizedSparseMoE) -> None:
        if not self.merged:
            return
        d_gu = torch.bmm(self.gate_up_A, self.gate_up_B) * self.scaling
        d_dn = torch.bmm(self.down_A, self.down_B) * self.scaling
        moe.w_gate_up.sub_(d_gu.to(moe.w_gate_up.dtype))
        moe.w_down.sub_(d_dn.to(moe.w_down.dtype))
        self.merged = False


def _matches_target(full_name: str, child_name: str, targets: Sequence[str]) -> bool:
    for t in targets:
        if child_name == t or full_name.endswith(f".{t}") or full_name == t:
            return True
    return False


def apply_lora(model: nn.Module, config: LoraConfig) -> nn.Module:
    """
    Freeze base parameters and inject `LoRALinear` (and optional `LoRAMoEAdapter`)
    into `model` in-place. Returns `model` with attached `model.lora_config`.
    """
    # 1. Freeze all existing parameters first
    for p in model.parameters():
        p.requires_grad_(False)

    # 2. Replace matching nn.Linear modules with LoRALinear
    replacements: List[Tuple[nn.Module, str, LoRALinear]] = []
    for parent_name, parent in model.named_modules():
        if isinstance(parent, LoRALinear):
            continue
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and _matches_target(
                full_name, child_name, config.target_modules
            ):
                wrapped = LoRALinear(
                    base_layer=child,
                    r=config.r,
                    alpha=config.alpha,
                    dropout=config.dropout,
                    use_dora=config.use_dora,
                    use_rslora=config.use_rslora,
                )
                replacements.append((parent, child_name, wrapped))

    for parent, child_name, wrapped in replacements:
        setattr(parent, child_name, wrapped)

    # 3. Optionally attach 3D Expert LoRA adapters to VectorizedSparseMoE modules
    if config.adapt_moe_experts:
        moe_rank = config.moe_r or config.r
        for module in model.modules():
            if isinstance(module, VectorizedSparseMoE):
                module.lora_adapter = LoRAMoEAdapter(
                    moe=module,
                    r=moe_rank,
                    alpha=config.alpha,
                    dropout=config.dropout,
                    use_rslora=config.use_rslora,
                )

    # 4. Optional additional trainable parameters (norms, embeddings, modules_to_save)
    if config.train_norms:
        for name, p in model.named_parameters():
            if any(k in name.lower() for k in ("norm", "attn_res", "moe_res")):
                p.requires_grad_(True)
    if config.train_embeddings:
        for name, p in model.named_parameters():
            if "embed_tokens" in name or "lm_head" in name:
                p.requires_grad_(True)
    if config.modules_to_save:
        for name, p in model.named_parameters():
            if any(m in name for m in config.modules_to_save):
                p.requires_grad_(True)

    setattr(model, "lora_config", config)
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Losslessly fold all LoRA/DoRA/MoE-LoRA updates into base weights for zero-overhead inference."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
        elif isinstance(module, VectorizedSparseMoE) and isinstance(
            module.lora_adapter, LoRAMoEAdapter
        ):
            module.lora_adapter.merge_into(module)
    return model


def unmerge_lora(model: nn.Module) -> nn.Module:
    """Restore base weights and active LoRA adapters after `merge_lora()`."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
        elif isinstance(module, VectorizedSparseMoE) and isinstance(
            module.lora_adapter, LoRAMoEAdapter
        ):
            module.lora_adapter.unmerge_from(module)
    return model


def get_lora_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    """Extract ONLY trainable / LoRA adapter parameters (tiny checkpoint size!)."""
    adapter_sd: Dict[str, Tensor] = {}
    for name, p in model.named_parameters():
        if (
            p.requires_grad
            or "lora_A" in name
            or "lora_B" in name
            or "dora_magnitude" in name
            or "lora_adapter" in name
        ):
            adapter_sd[name] = p.detach().cpu().contiguous()
    # Preserve DeepSeek-V3 MoE expert_bias buffers so reloaded adapters match routing bit-for-bit
    for name, buf in model.named_buffers():
        if name.endswith("expert_bias"):
            adapter_sd[name] = buf.detach().cpu().contiguous()
    return adapter_sd


def save_lora_adapter(
    model: nn.Module,
    save_directory: Union[str, Path],
    safe_serialization: Optional[bool] = None,
) -> Path:
    """Save `adapter_config.json` + compact adapter-only weights (`.safetensors` by default)."""
    cfg = getattr(model, "lora_config", None)
    if cfg is None or not isinstance(cfg, LoraConfig):
        raise ValueError("Model does not have an attached `lora_config`; call `apply_lora()` first.")

    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "adapter_config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    use_safe = has_safetensors() if safe_serialization is None else safe_serialization
    adapter_sd = get_lora_state_dict(model)
    save_state_dict(
        adapter_sd,
        save_dir,
        safe_serialization=use_safe,
        filename_prefix="adapter_model",
        metadata={"adapter_type": "farai_lora"},
    )
    return save_dir


def load_lora_adapter(
    model: nn.Module,
    adapter_directory: Union[str, Path],
    apply_if_missing: bool = True,
) -> nn.Module:
    """Load `adapter_config.json` + adapter weights onto a base `FaraiForCausalLM`."""
    adapter_dir = Path(adapter_directory)
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = LoraConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    if apply_if_missing and getattr(model, "lora_config", None) is None:
        apply_lora(model, cfg)

    sd, _ = load_state_dict_from_dir(adapter_dir, device="cpu", filename_prefix="adapter_model")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA adapter keys: {unexpected[:5]}")
    _ = missing
    return model


def count_trainable_parameters(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "trainable": int(trainable),
        "total": int(total),
        "trainable_pct": (100.0 * trainable / float(max(1, total))),
    }
