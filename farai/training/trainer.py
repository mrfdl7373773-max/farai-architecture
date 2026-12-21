"""
Production-Grade Pretraining & Multimodal SFT Trainer for Farai.

Capabilities:
  - Decoupled AdamW parameter groups (no weight decay on norms, biases,
    embeddings, AttentionResidual queries/scales, or attention sink keys) with
    auto-fused CUDA AdamW when supported
  - Flexible LR schedules: `"cosine"`, `"wsd"` (Warmup-Stable-Decay),
    `"linear"`, and `"constant"`
  - Automatic `torch.amp.GradScaler` protection for `float16` (Colab T4 / V100)
    with overflow detection, safe unscale-before-clip, and checkpointing
  - Multi-GPU **DDP** (with `no_sync()` during grad accumulation) and
    **FSDP2 / FSDP1** + distributed DeepSeek-V3 MoE bias synchronization
  - Optional `torch.compile` integration (per-layer or full model)
  - Optional Exponential Moving Average (EMA) weights (`ModelEMA`)
  - Built-in `evaluate()` (Perplexity / BPB / Accuracy) & full `fit()` loop
    with rotating checkpoints, best-model safetensors export, and pluggable
    experiment loggers (Console, JSONL, TensorBoard, WandB)
"""

from __future__ import annotations

import copy
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from ..compile import CompileConfig, compile_model
from ..evaluation.perplexity import EvalMetrics, evaluate_perplexity
from ..model import FaraiForCausalLM
from .distributed import (
    DistributedConfig,
    DistributedContext,
    all_reduce_mean,
    all_reduce_sum,
    barrier,
    get_distributed_context,
    get_full_model_state_dict,
    is_main_process,
    maybe_no_sync,
    move_batch_to_device,
    unwrap_model,
    wrap_ddp,
    wrap_fsdp,
)
from .logging import MetricLogger


@dataclass
class FaraiTrainConfig:
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    max_steps: int = 10_000
    lr_schedule: Literal["cosine", "wsd", "linear", "constant"] = "cosine"
    wsd_decay_fraction: float = 0.2  # Fraction of post-warmup steps spent decaying in WSD
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    moe_bias_update_rate: Optional[float] = None
    use_amp: bool = False
    amp_dtype: torch.dtype = torch.bfloat16
    # None -> auto-enable GradScaler whenever use_amp=True and amp_dtype==torch.float16
    use_grad_scaler: Optional[bool] = None
    grad_scaler_init_scale: float = 65536.0
    use_fused_adamw: Optional[bool] = None  # Auto-enabled on CUDA when available
    # Optional EMA weights
    use_ema: bool = False
    ema_decay: float = 0.999
    # Optional distributed & torch.compile configs
    distributed: Optional[DistributedConfig] = None
    compile_config: Optional[CompileConfig] = None
    # High-level `fit()` defaults
    grad_accum_steps: int = 1
    log_every: int = 10
    eval_every: Optional[int] = None
    save_every: Optional[int] = None
    keep_last_k_checkpoints: int = 3


@dataclass
class TrainStepMetrics:
    step: int
    lr: float
    loss: float
    lm_loss: float
    aux_loss: float
    z_loss: float
    mtp_loss: Optional[float]
    mtp_cluster_loss: Optional[float]
    grad_norm: float
    load_max_ratio: float
    active_expert_frac: float
    routing_entropy: float
    grad_scale: float = 1.0
    step_skipped: bool = False
    step_tokens: int = 0
    tokens_per_sec: float = 0.0
    peak_vram_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelEMA:
    """Exponential Moving Average shadow weights for smoother eval/RL checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        raw = unwrap_model(model)
        self.shadow: Dict[str, Tensor] = {
            k: v.detach().float().clone()
            for k, v in raw.named_parameters()
            if v.requires_grad
        }
        self._backup: Optional[Dict[str, Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw = unwrap_model(model)
        d = self.decay
        for name, p in raw.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        raw = unwrap_model(model)
        self._backup = {}
        for name, p in raw.named_parameters():
            if name in self.shadow:
                self._backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if self._backup is None:
            return
        raw = unwrap_model(model)
        for name, p in raw.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name].to(device=p.device, dtype=p.dtype))
        self._backup = None

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def build_optimizer(
    model: nn.Module,
    cfg: FaraiTrainConfig,
) -> torch.optim.AdamW:
    """
    Create decoupled AdamW optimizer excluding norms, biases, embeddings,
    AttnRes queries, and sink keys from weight decay.
    """
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen: set[int] = set()

    no_decay_keywords = (
        "bias",
        "norm",
        "embed",
        "query",
        "log_scale",
        "sink_key",
        "dora_magnitude",
    )

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lname = name.lower()
        if param.ndim < 2 or any(k in lname for k in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Auto-enable fused CUDA AdamW when all trainable params live on CUDA
    all_params = decay_params + no_decay_params
    on_cuda = bool(all_params) and all(p.is_cuda for p in all_params)
    want_fused = cfg.use_fused_adamw if cfg.use_fused_adamw is not None else on_cuda
    kwargs: Dict[str, Any] = {"lr": cfg.lr, "betas": cfg.betas, "eps": cfg.eps}
    if want_fused and on_cuda:
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(param_groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(param_groups, **kwargs)


def compute_lr(step: int, cfg: FaraiTrainConfig) -> float:
    """Compute scheduled learning rate (`cosine`, `wsd`, `linear`, or `constant`)."""
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if step >= cfg.max_steps:
        return cfg.min_lr

    post_steps = max(1, cfg.max_steps - cfg.warmup_steps)
    elapsed = step - cfg.warmup_steps

    if cfg.lr_schedule == "linear":
        progress = float(elapsed) / float(post_steps)
        return cfg.min_lr + (cfg.lr - cfg.min_lr) * (1.0 - progress)

    if cfg.lr_schedule == "wsd":
        decay_steps = max(1, int(round(post_steps * max(0.0, min(1.0, cfg.wsd_decay_fraction)))))
        stable_end = cfg.max_steps - decay_steps
        if step < stable_end:
            return cfg.lr
        progress = float(step - stable_end) / float(max(1, decay_steps))
        # Cosine cooldown during the final WSD decay phase
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine

    # Default: cosine decay
    progress = float(elapsed) / float(post_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def cosine_lr(step: int, cfg: FaraiTrainConfig) -> float:
    """Backwards-compatible alias for `compute_lr`."""
    return compute_lr(step, cfg)


def _should_enable_grad_scaler(cfg: FaraiTrainConfig, device_type: str) -> bool:
    if cfg.use_grad_scaler is not None:
        return bool(cfg.use_grad_scaler)
    # Auto-enable GradScaler whenever AMP runs in float16 (critical for Colab T4 / V100!)
    return bool(cfg.use_amp and cfg.amp_dtype == torch.float16 and device_type in ("cuda", "cpu"))


class FaraiTrainer:
    """
    Production Pretraining & Multimodal SFT Trainer for `FaraiForCausalLM`.

    Supports single-device CPU/GPU, Colab T4 float16 (auto `GradScaler`),
    multi-GPU DDP / FSDP2 / FSDP1, `torch.compile`, EMA, `evaluate()`, `fit()`,
    and pluggable experiment loggers.
    """

    def __init__(
        self,
        model: nn.Module,
        train_config: FaraiTrainConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
        logger: Optional[MetricLogger] = None,
        dist_ctx: Optional[DistributedContext] = None,
    ):
        self.cfg = train_config
        self.logger = logger
        self.dist_ctx = dist_ctx or get_distributed_context(
            device=next(model.parameters()).device
        )

        # Optional torch.compile before DDP/FSDP (per-layer compile composes cleanly with FSDP2!)
        if train_config.compile_config is not None and train_config.compile_config.enabled:
            raw = unwrap_model(model)
            if isinstance(raw, FaraiForCausalLM):
                model = compile_model(raw, train_config.compile_config)

        # Optional DDP / FSDP wrapping
        if train_config.distributed is not None and train_config.distributed.strategy != "none":
            strat = train_config.distributed.strategy
            if strat == "ddp":
                model = wrap_ddp(
                    model,
                    ctx=self.dist_ctx,
                    find_unused_parameters=train_config.distributed.find_unused_parameters,
                    broadcast_buffers=train_config.distributed.ddp_broadcast_buffers,
                )
            elif strat in ("fsdp", "fsdp2"):
                raw = unwrap_model(model)
                assert isinstance(raw, FaraiForCausalLM)
                model = wrap_fsdp(raw, cfg=train_config.distributed, ctx=self.dist_ctx)

        self.model = model
        self.optimizer = optimizer or build_optimizer(self.model, train_config)

        device_type = next(self.model.parameters()).device.type
        scaler_enabled = _should_enable_grad_scaler(train_config, device_type)
        # torch.amp.GradScaler works on both "cuda" and "cpu" in PyTorch >= 2.4
        scaler_device = device_type if device_type in ("cuda", "cpu") else "cpu"
        self.scaler = torch.amp.GradScaler(
            device=scaler_device,
            init_scale=train_config.grad_scaler_init_scale,
            enabled=scaler_enabled,
        )

        self.ema: Optional[ModelEMA] = (
            ModelEMA(self.model, decay=train_config.ema_decay) if train_config.use_ema else None
        )
        self.global_step: int = 0
        self.tokens_seen: int = 0
        self.best_eval_loss: float = float("inf")
        self._saved_checkpoints: List[Path] = []

        if self.logger is not None:
            raw = unwrap_model(self.model)
            hp = {
                "train_config": {
                    k: str(v) if isinstance(v, torch.dtype) else v
                    for k, v in asdict(train_config).items()
                },
                "world_size": self.dist_ctx.world_size,
            }
            if isinstance(raw, FaraiForCausalLM):
                hp["model_config"] = raw.config.to_dict()
            self.logger.log_hyperparams(hp)

    @property
    def raw_model(self) -> FaraiForCausalLM:
        return unwrap_model(self.model)  # type: ignore[return-value]

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def train_step(
        self,
        micro_batches: Sequence[Dict[str, Any]],
    ) -> TrainStepMetrics:
        """
        Execute one full optimizer step over a list of micro-batches (gradient
        accumulation) with automatic DDP `no_sync()`, float16 `GradScaler`,
        gradient clipping, distributed MoE bias updates, and optional EMA.
        """
        if not micro_batches:
            raise ValueError("micro_batches must be non-empty.")

        t_start = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        lr = compute_lr(self.global_step, self.cfg)
        self._set_lr(lr)

        n_micro = len(micro_batches)
        accum = float(n_micro)
        dev = next(self.model.parameters()).device
        device_type = dev.type

        sum_loss = 0.0
        sum_lm = 0.0
        sum_aux = 0.0
        sum_z = 0.0
        mtp_vals: List[float] = []
        mtp_c_vals: List[float] = []
        max_ratios: List[float] = []
        act_fracs: List[float] = []
        entropies: List[float] = []
        local_tokens = 0

        for idx, raw_mb in enumerate(micro_batches):
            mb = move_batch_to_device(raw_mb, dev)
            is_last_micro = idx == (n_micro - 1)
            # Count supervised tokens for throughput telemetry
            if "targets" in mb and isinstance(mb["targets"], Tensor):
                local_tokens += int((mb["targets"] != -100).sum().item())
            elif "input_ids" in mb and isinstance(mb["input_ids"], Tensor):
                local_tokens += int(mb["input_ids"].numel())

            with maybe_no_sync(self.model, enable_no_sync=(not is_last_micro)):
                with torch.autocast(
                    device_type=device_type,
                    dtype=self.cfg.amp_dtype,
                    enabled=self.cfg.use_amp,
                ):
                    out = self.model(use_cache=False, **mb)
                    if out.loss is None:
                        raise ValueError("Every training micro-batch must provide `targets`.")
                    scaled_loss = out.loss / accum

                if self.scaler.is_enabled():
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            sum_loss += float(out.loss.detach().float().item()) / accum
            sum_lm += (
                float(out.lm_loss.detach().float().item()) / accum
                if out.lm_loss is not None
                else 0.0
            )
            sum_aux += (
                float(out.aux_loss.detach().float().item()) / accum
                if out.aux_loss is not None
                else 0.0
            )
            sum_z += (
                float(out.z_loss.detach().float().item()) / accum
                if out.z_loss is not None
                else 0.0
            )
            if out.mtp_loss is not None:
                mtp_vals.append(float(out.mtp_loss.detach().float().item()))
            if out.mtp_cluster_loss is not None:
                mtp_c_vals.append(float(out.mtp_cluster_loss.detach().float().item()))
            if out.moe_metrics:
                max_ratios.append(out.moe_metrics["load_max_ratio"])
                act_fracs.append(out.moe_metrics["active_expert_frac"])
                entropies.append(out.moe_metrics["routing_entropy"])

        # Unscale BEFORE gradient clipping when GradScaler is active!
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)

        trainable_params = [p for p in self.model.parameters() if p.grad is not None]
        if trainable_params:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.grad_clip)
            grad_norm = float(grad_norm_t.item())
        else:
            grad_norm = 0.0

        step_skipped = False
        grad_scale = 1.0
        if self.scaler.is_enabled():
            scale_before = float(self.scaler.get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = float(self.scaler.get_scale())
            grad_scale = scale_after
            # If GradScaler lowered the scale, optimizer.step() was skipped due to fp16 overflow
            step_skipped = scale_after < scale_before
        else:
            self.optimizer.step()

        # DeepSeek-V3 out-of-graph dynamic MoE expert bias update (all_reduce synced across GPUs!)
        if not step_skipped:
            self.raw_model.update_moe_biases(
                rate=self.cfg.moe_bias_update_rate,
                sync_distributed=True,
            )
            if self.ema is not None:
                self.ema.update(self.model)

        self.global_step += 1

        global_tokens = int(round(all_reduce_sum(local_tokens, device=dev)))
        self.tokens_seen += global_tokens
        elapsed = max(1e-6, time.perf_counter() - t_start)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
            if dev.type == "cuda"
            else 0.0
        )

        # Average scalar loss telemetry cleanly across distributed ranks
        g_loss = all_reduce_mean(sum_loss, device=dev)
        g_lm = all_reduce_mean(sum_lm, device=dev)
        g_aux = all_reduce_mean(sum_aux, device=dev)
        g_z = all_reduce_mean(sum_z, device=dev)

        return TrainStepMetrics(
            step=self.global_step,
            lr=lr,
            loss=g_loss,
            lm_loss=g_lm,
            aux_loss=g_aux,
            z_loss=g_z,
            mtp_loss=(sum(mtp_vals) / len(mtp_vals) if mtp_vals else None),
            mtp_cluster_loss=(sum(mtp_c_vals) / len(mtp_c_vals) if mtp_c_vals else None),
            grad_norm=grad_norm,
            load_max_ratio=(sum(max_ratios) / len(max_ratios) if max_ratios else 0.0),
            active_expert_frac=(sum(act_fracs) / len(act_fracs) if act_fracs else 0.0),
            routing_entropy=(sum(entropies) / len(entropies) if entropies else 0.0),
            grad_scale=grad_scale,
            step_skipped=step_skipped,
            step_tokens=global_tokens,
            tokens_per_sec=global_tokens / elapsed,
            peak_vram_mb=peak_vram_mb,
        )

    @torch.no_grad()
    def evaluate(
        self,
        eval_loader: Iterable[Dict[str, Any]],
        max_batches: Optional[int] = None,
        use_ema: bool = True,
        tokenizer: Optional[Any] = None,
        bytes_per_token: Optional[float] = None,
    ) -> EvalMetrics:
        """Run distributed-aware perplexity & accuracy evaluation (optionally using EMA weights)."""
        applied_ema = bool(use_ema and self.ema is not None)
        if applied_ema and self.ema is not None:
            self.ema.apply_to(self.model)
        try:
            metrics = evaluate_perplexity(
                model=self.model,
                dataloader=eval_loader,
                max_batches=max_batches,
                use_amp=self.cfg.use_amp,
                amp_dtype=self.cfg.amp_dtype,
                tokenizer=tokenizer,
                bytes_per_token=bytes_per_token,
            )
        finally:
            if applied_ema and self.ema is not None:
                self.ema.restore(self.model)

        if self.logger is not None:
            self.logger.log_metrics(metrics.to_dict(), step=self.global_step, prefix="eval")
        return metrics

    def fit(
        self,
        train_loader: Iterable[Dict[str, Any]],
        eval_loader: Optional[Iterable[Dict[str, Any]]] = None,
        max_steps: Optional[int] = None,
        grad_accum_steps: Optional[int] = None,
        log_every: Optional[int] = None,
        eval_every: Optional[int] = None,
        eval_max_batches: Optional[int] = None,
        save_every: Optional[int] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        export_best_safetensors: bool = True,
    ) -> List[TrainStepMetrics]:
        """
        High-level production training loop over `train_loader` with gradient
        accumulation, periodic evaluation, experiment logging, best-model
        safetensors export, and rotating checkpoints.
        """
        target_steps = int(max_steps if max_steps is not None else self.cfg.max_steps)
        accum_n = max(1, int(grad_accum_steps if grad_accum_steps is not None else self.cfg.grad_accum_steps))
        log_int = max(1, int(log_every if log_every is not None else self.cfg.log_every))
        eval_int = eval_every if eval_every is not None else self.cfg.eval_every
        save_int = save_every if save_every is not None else self.cfg.save_every
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None

        history: List[TrainStepMetrics] = []
        epoch = 0
        micro_buf: List[Dict[str, Any]] = []

        while self.global_step < target_steps:
            # Update DistributedSampler / StreamingDataset epoch for fresh shuffle
            sampler = getattr(train_loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            ds = getattr(train_loader, "dataset", None)
            if ds is not None and hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

            saw_any = False
            for batch in train_loader:
                saw_any = True
                micro_buf.append(batch)
                if len(micro_buf) < accum_n:
                    continue

                m = self.train_step(micro_buf)
                micro_buf.clear()
                history.append(m)

                if self.logger is not None and (m.step % log_int == 0 or m.step == target_steps):
                    self.logger.log_metrics(m.to_dict(), step=m.step, prefix="train")

                if eval_loader is not None and eval_int and (m.step % eval_int == 0):
                    ev = self.evaluate(eval_loader, max_batches=eval_max_batches)
                    if ev.lm_loss < self.best_eval_loss:
                        self.best_eval_loss = ev.lm_loss
                        if ckpt_root is not None and export_best_safetensors and is_main_process():
                            self.raw_model.save_pretrained(
                                ckpt_root / "best_model",
                                safe_serialization=True,
                            )

                if ckpt_root is not None and save_int and (m.step % save_int == 0):
                    ckpt_path = ckpt_root / f"step_{m.step:07d}.pt"
                    self.save_checkpoint(ckpt_path)
                    self._rotate_checkpoints(ckpt_path)

                if self.global_step >= target_steps:
                    break

            if not saw_any:
                break
            epoch += 1

        # Flush trailing micro-batches if we stopped before target_steps
        if micro_buf and self.global_step < target_steps:
            m = self.train_step(micro_buf)
            micro_buf.clear()
            history.append(m)
            if self.logger is not None:
                self.logger.log_metrics(m.to_dict(), step=m.step, prefix="train")

        if self.logger is not None:
            self.logger.flush()
        return history

    def _rotate_checkpoints(self, newest: Path) -> None:
        if not is_main_process():
            return
        self._saved_checkpoints.append(newest)
        k = self.cfg.keep_last_k_checkpoints
        if k > 0:
            while len(self._saved_checkpoints) > k:
                old = self._saved_checkpoints.pop(0)
                if old.exists():
                    if old.is_dir():
                        shutil.rmtree(old, ignore_errors=True)
                    else:
                        old.unlink(missing_ok=True)

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """
        Save resumable training checkpoint (model, optimizer, GradScaler, EMA,
        step/token counters, RNG state). Rank-0 safe for DDP and FSDP!
        """
        state_dict = get_full_model_state_dict(self.model)
        if not is_main_process():
            barrier()
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "global_step": self.global_step,
            "tokens_seen": self.tokens_seen,
            "best_eval_loss": self.best_eval_loss,
            "model_state_dict": state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler.is_enabled() else None,
            "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
            "rng_state_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            payload["rng_state_cuda"] = torch.cuda.get_rng_state_all()

        torch.save(payload, path)
        barrier()

    def load_checkpoint(self, path: Union[str, Path], restore_rng: bool = False) -> int:
        """Load checkpoint saved by a previous `FaraiTrainer`."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.raw_model.load_state_dict(ckpt["model_state_dict"])
        self.raw_model.tie_weights()
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scaler_state_dict") is not None and self.scaler.is_enabled():
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("ema_state_dict") is not None and self.ema is not None:
            self.ema.load_state_dict(ckpt["ema_state_dict"])

        self.global_step = int(ckpt["global_step"])
        self.tokens_seen = int(ckpt.get("tokens_seen", 0))
        self.best_eval_loss = float(ckpt.get("best_eval_loss", float("inf")))

        if restore_rng and ckpt.get("rng_state_cpu") is not None:
            torch.set_rng_state(ckpt["rng_state_cpu"])
            if torch.cuda.is_available() and ckpt.get("rng_state_cuda") is not None:
                torch.cuda.set_rng_state_all(ckpt["rng_state_cuda"])

        return self.global_step
