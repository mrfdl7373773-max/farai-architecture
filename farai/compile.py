"""
`torch.compile` Kernel & Graph Optimization Utilities for Farai.

Supports two production compilation strategies:
  1. **Per-Block Compilation (`layers_only=True`, recommended for training & FSDP2)**:
     Compiles each `FaraiDecoderLayer` (and optional `MTPTransformerBlock`)
     individually — `O(1)` compile time regardless of depth, seamless with
     FSDP2, gradient checkpointing, and heterogeneous multimodal front-ends!
  2. **Full-Model Compilation (`layers_only=False`)**:
     Compiles the entire `FaraiForCausalLM` graph (ideal for static-shape
     inference with `StaticHybridKVCache`).
"""

from __future__ import annotations

import sysconfig
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn

from .model import FaraiForCausalLM


@dataclass
class CompileConfig:
    enabled: bool = True
    backend: str = "inductor"
    mode: Optional[
        Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]
    ] = "default"
    dynamic: Optional[bool] = True
    fullgraph: bool = False
    layers_only: bool = True
    compile_mtp: bool = False
    compile_lm_head: bool = False
    capture_scalar_outputs: bool = True


def compile_model(
    model: FaraiForCausalLM,
    cfg: Optional[CompileConfig] = None,
) -> nn.Module:
    """
    Apply `torch.compile` to `FaraiForCausalLM` (either per decoder block or
    full model) with safe Inductor settings.
    """
    cfg = cfg or CompileConfig()
    if not cfg.enabled:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile requires PyTorch >= 2.0.")

    # Allow Dynamo to trace scalar tensor ops cleanly when needed
    if cfg.capture_scalar_outputs and hasattr(torch, "_dynamo"):
        try:
            torch._dynamo.config.capture_scalar_outputs = True
        except Exception:
            pass

    compile_kwargs = {
        "backend": cfg.backend,
        "dynamic": cfg.dynamic,
        "fullgraph": cfg.fullgraph,
    }
    # CPU TorchInductor requires Python.h (python3-dev) for C++ extension compilation;
    # gracefully fall back to aot_eager on minimal CPU environments while keeping
    # full Inductor/Triton on CUDA and dev systems.
    on_cpu = all(not p.is_cuda for p in model.parameters())
    if cfg.backend == "inductor" and on_cpu:
        inc = sysconfig.get_path("include")
        if not inc or not (Path(inc) / "Python.h").exists():
            warnings.warn(
                "CPU TorchInductor requires Python C headers (Python.h); "
                "falling back to backend='aot_eager' for torch.compile.",
                RuntimeWarning,
                stacklevel=2,
            )
            compile_kwargs["backend"] = "aot_eager"

    if cfg.mode is not None and compile_kwargs["backend"] == "inductor":
        compile_kwargs["mode"] = cfg.mode

    if cfg.layers_only:
        for i in range(len(model.layers)):
            model.layers[i] = torch.compile(model.layers[i], **compile_kwargs)  # type: ignore[assignment]
        if cfg.compile_mtp and model.mtp_drafter is not None:
            for i in range(len(model.mtp_drafter.layers)):
                model.mtp_drafter.layers[i] = torch.compile(
                    model.mtp_drafter.layers[i], **compile_kwargs
                )  # type: ignore[assignment]
        if cfg.compile_lm_head:
            model.lm_head = torch.compile(model.lm_head, **compile_kwargs)  # type: ignore[assignment]
        return model

    return torch.compile(model, **compile_kwargs)  # type: ignore[return-value]
