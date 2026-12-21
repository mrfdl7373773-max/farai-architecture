"""
Distributed Multi-GPU / Multi-Node Infrastructure for Farai (DDP & FSDP2 / FSDP1).

Features:
  - Auto-detection of `torchrun` / SLURM / single-process environments.
  - Automatic backend selection (`nccl` for CUDA, `gloo` for CPU testing).
  - `wrap_ddp(...)` with gradient-accumulation `no_sync()` support.
  - `wrap_fsdp(...)` supporting BOTH PyTorch 2.5+ composable **FSDP2**
    (`torch.distributed.fsdp.fully_shard` on `FaraiDecoderLayer` & `MTPTransformerBlock`)
    AND classic **FSDP1** (`FullyShardedDataParallel` with `ModuleWrapPolicy`).
  - `unwrap_model(...)` seamlessly peeling `DDP`, `FSDP`, and `torch.compile` (`_orig_mod`).
  - Full-state-dict gathering/loading compatible with FSDP2/FSDP1 via PyTorch DCP
    (`torch.distributed.checkpoint.state_dict`).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Literal, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from ..model import FaraiDecoderLayer, FaraiForCausalLM
from ..modules.mtp import MTPTransformerBlock


@dataclass
class DistributedConfig:
    strategy: Literal["none", "ddp", "fsdp", "fsdp2"] = "none"
    backend: Optional[str] = None  # Auto: "nccl" on CUDA, "gloo" on CPU
    # Default True so native multimodal stems & reasoning heads don't stall DDP on text-only batches
    find_unused_parameters: bool = True
    ddp_broadcast_buffers: bool = True
    fsdp_sharding_strategy: Literal["full_shard", "shard_grad_op", "no_shard"] = "full_shard"
    fsdp_mixed_precision_dtype: Optional[torch.dtype] = torch.bfloat16
    fsdp_cpu_offload: bool = False
    fsdp_reshard_after_forward: bool = True
    timeout_seconds: int = 1800


@dataclass
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: Optional[str] = None

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def get_distributed_context(device: Optional[Union[str, torch.device]] = None) -> DistributedContext:
    """Inspect current distributed state without initializing a process group."""
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if device is not None:
            dev = torch.device(device)
        elif torch.cuda.is_available():
            dev = torch.device(f"cuda:{local_rank % torch.cuda.device_count()}")
        else:
            dev = torch.device("cpu")
        return DistributedContext(
            enabled=True,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=dev,
            backend=dist.get_backend(),
        )

    if device is not None:
        dev = torch.device(device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    return DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=dev,
        backend=None,
    )


def init_distributed(
    backend: Optional[str] = None,
    timeout_seconds: int = 1800,
) -> DistributedContext:
    """
    Initialize `torch.distributed` when launched via `torchrun` / multi-process
    (`WORLD_SIZE > 1`), or return a clean single-process context otherwise.
    """
    if dist.is_available() and dist.is_initialized():
        return get_distributed_context()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size <= 1:
        return get_distributed_context()

    use_cuda = torch.cuda.is_available()
    chosen_backend = backend or ("nccl" if use_cuda else "gloo")

    if use_cuda:
        torch.cuda.set_device(local_rank % torch.cuda.device_count())
        device = torch.device(f"cuda:{local_rank % torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")

    from datetime import timedelta

    dist.init_process_group(
        backend=chosen_backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_seconds),
    )
    return DistributedContext(
        enabled=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=chosen_backend,
    )


def destroy_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def is_main_process() -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return True
    return dist.get_rank() == 0


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def all_reduce_sum(value: Union[float, int, Tensor], device: Optional[torch.device] = None) -> float:
    if isinstance(value, Tensor):
        t = value.detach().clone().float()
    else:
        t = torch.tensor(float(value), dtype=torch.float32, device=device or "cpu")
    if is_distributed():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def all_reduce_mean(value: Union[float, int, Tensor], device: Optional[torch.device] = None) -> float:
    total = all_reduce_sum(value, device=device)
    if is_distributed():
        return total / float(dist.get_world_size())
    return total


def unwrap_model(model: nn.Module) -> nn.Module:
    """
    Peel DDP, FSDP, and `torch.compile` (`_orig_mod`) wrappers to reach the
    underlying `FaraiForCausalLM` module.
    """
    cur: nn.Module = model
    while True:
        if hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        else:
            break
    return cur


def move_batch_to_device(batch: Dict[str, Any], device: Union[str, torch.device]) -> Dict[str, Any]:
    """Recursively move tensors (including nested multimodal `List[List[Tensor]]`) to `device`."""
    dev = torch.device(device)
    non_blocking = dev.type == "cuda"

    def _move(obj: Any) -> Any:
        if isinstance(obj, Tensor):
            return obj.to(device=dev, non_blocking=non_blocking)
        if isinstance(obj, list):
            return [_move(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_move(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _move(v) for k, v in obj.items()}
        return obj

    return {k: _move(v) for k, v in batch.items()}


@contextlib.contextmanager
def maybe_no_sync(model: nn.Module, enable_no_sync: bool) -> Iterator[None]:
    """
    Skip redundant DDP / FSDP gradient all-reduce on intermediate gradient
    accumulation micro-steps.
    """
    if enable_no_sync and hasattr(model, "no_sync") and callable(model.no_sync):
        with model.no_sync():
            yield
    elif enable_no_sync and hasattr(model, "set_requires_gradient_sync"):
        # FSDP2 composable API
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        yield


def wrap_ddp(
    model: nn.Module,
    ctx: Optional[DistributedContext] = None,
    find_unused_parameters: bool = False,
    broadcast_buffers: bool = True,
) -> nn.Module:
    """Wrap `model` with PyTorch `DistributedDataParallel`."""
    ctx = ctx or get_distributed_context()
    model = model.to(ctx.device)
    if not ctx.enabled or ctx.world_size <= 1:
        return model

    ddp_kwargs: Dict[str, Any] = {
        "find_unused_parameters": find_unused_parameters,
        "broadcast_buffers": broadcast_buffers,
    }
    if ctx.device.type == "cuda":
        ddp_kwargs["device_ids"] = [ctx.device.index]
        ddp_kwargs["output_device"] = ctx.device.index

    return torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)


def wrap_fsdp(
    model: FaraiForCausalLM,
    cfg: Optional[DistributedConfig] = None,
    ctx: Optional[DistributedContext] = None,
) -> nn.Module:
    """
    Wrap `FaraiForCausalLM` with FSDP2 (`fully_shard`, preferred on PyTorch >=2.5)
    or FSDP1 (`FullyShardedDataParallel` with `ModuleWrapPolicy` on decoder & MTP layers).
    """
    cfg = cfg or DistributedConfig(strategy="fsdp2")
    ctx = ctx or get_distributed_context()
    if not ctx.enabled or ctx.world_size <= 1:
        return model.to(ctx.device)

    use_fsdp2 = cfg.strategy == "fsdp2" or (
        cfg.strategy == "fsdp" and hasattr(torch.distributed.fsdp, "fully_shard")
    )

    if use_fsdp2:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

        mp_policy = MixedPrecisionPolicy(
            param_dtype=cfg.fsdp_mixed_precision_dtype,
            reduce_dtype=torch.float32,
        )
        offload = CPUOffloadPolicy() if cfg.fsdp_cpu_offload else None
        reshard = cfg.fsdp_reshard_after_forward and (cfg.fsdp_sharding_strategy == "full_shard")

        kwargs: Dict[str, Any] = {
            "mp_policy": mp_policy,
            "reshard_after_forward": reshard,
        }
        if offload is not None:
            kwargs["offload_policy"] = offload

        # Shard each transformer block & MTP block individually, then root model
        for layer in model.layers:
            fully_shard(layer, **kwargs)
        if model.mtp_drafter is not None:
            for mtp_layer in model.mtp_drafter.layers:
                fully_shard(mtp_layer, **kwargs)
        fully_shard(model, **kwargs)
        return model

    # Classic FSDP1 fallback
    import functools
    from torch.distributed.fsdp import (
        CPUOffload,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    strat_map = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    mp = None
    if cfg.fsdp_mixed_precision_dtype is not None:
        mp = MixedPrecision(
            param_dtype=cfg.fsdp_mixed_precision_dtype,
            reduce_dtype=torch.float32,
            buffer_dtype=cfg.fsdp_mixed_precision_dtype,
        )
    policy = ModuleWrapPolicy({FaraiDecoderLayer, MTPTransformerBlock})
    return FSDP(
        model.to(ctx.device),
        auto_wrap_policy=policy,
        sharding_strategy=strat_map.get(cfg.fsdp_sharding_strategy, ShardingStrategy.FULL_SHARD),
        mixed_precision=mp,
        cpu_offload=CPUOffload(offload_params=cfg.fsdp_cpu_offload),
        device_id=ctx.device if ctx.device.type == "cuda" else None,
        use_orig_params=True,
    )


def get_full_model_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    """
    Gather a full CPU state_dict transparently across single-device, DDP,
    `torch.compile`, FSDP1, and FSDP2 models.
    """
    if is_distributed():
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
            )

            opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
            return get_model_state_dict(model, options=opts)
        except Exception:
            pass
    return {k: v.detach().cpu() for k, v in unwrap_model(model).state_dict().items()}
