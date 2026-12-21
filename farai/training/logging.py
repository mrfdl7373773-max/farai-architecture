"""
Composable Experiment Tracking & Metric Loggers for Farai.

Includes:
  - `ConsoleLogger`: clean human-readable training progress on rank 0
  - `JSONLLogger`: zero-dependency structured append-only `.jsonl` log file
  - `TensorBoardLogger`: lazy-imported `SummaryWriter` integration
  - `WandBLogger`: lazy-imported Weights & Biases (`wandb`) integration
  - `CompositeLogger`: broadcast metrics to any combination of backends
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .distributed import is_main_process


class MetricLogger:
    """Base protocol for Farai experiment loggers."""

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.flush()


def _flatten_numeric(metrics: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in metrics.items():
        if v is None:
            continue
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, bool):
            out[key] = float(int(v))
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


class ConsoleLogger(MetricLogger):
    """Rank-0 stdout logger with clean compact formatting."""

    def __init__(self, print_fn=print, rank_zero_only: bool = True):
        self._print = print_fn
        self.rank_zero_only = rank_zero_only

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "train") -> None:
        if self.rank_zero_only and not is_main_process():
            return
        parts = [f"[{prefix} step={step}]"]
        for k, v in metrics.items():
            if v is None:
                continue
            if isinstance(v, float):
                if abs(v) > 0 and abs(v) < 1e-3:
                    parts.append(f"{k}={v:.2e}")
                else:
                    parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        self._print(" ".join(parts))


class JSONLLogger(MetricLogger):
    """Zero-dependency structured JSONL metrics logger (offline-friendly)."""

    def __init__(self, log_path: Union[str, Path], rank_zero_only: bool = True):
        self.log_path = Path(log_path)
        self.rank_zero_only = rank_zero_only
        if not self.rank_zero_only or is_main_process():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        if self.rank_zero_only and not is_main_process():
            return
        hp_path = self.log_path.parent / "hparams.json"
        hp_path.write_text(json.dumps(params, indent=2, default=str) + "\n", encoding="utf-8")

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        if self.rank_zero_only and not is_main_process():
            return
        record: Dict[str, Any] = {
            "timestamp": time.time(),
            "step": int(step),
            **({"split": prefix} if prefix else {}),
        }
        for k, v in metrics.items():
            if v is not None:
                record[k] = v
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


class TensorBoardLogger(MetricLogger):
    """Optional TensorBoard logger (`pip install tensorboard`)."""

    def __init__(self, log_dir: Union[str, Path], rank_zero_only: bool = True):
        self.rank_zero_only = rank_zero_only
        self.log_dir = Path(log_dir)
        self.writer = None
        if not self.rank_zero_only or is_main_process():
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise ImportError(
                    "TensorBoardLogger requires `tensorboard`. Install with `pip install tensorboard`."
                ) from exc
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        if self.writer is not None:
            self.writer.add_text("hyperparameters", json.dumps(params, indent=2, default=str), 0)

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        if self.writer is None:
            return
        for key, val in _flatten_numeric(metrics, prefix=prefix).items():
            self.writer.add_scalar(key, val, global_step=step)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None


class WandBLogger(MetricLogger):
    """Optional Weights & Biases logger (`pip install wandb`)."""

    def __init__(
        self,
        project: str = "farai",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        mode: Optional[str] = None,
        rank_zero_only: bool = True,
        **init_kwargs: Any,
    ):
        self.rank_zero_only = rank_zero_only
        self._wandb = None
        self.run = None
        if not self.rank_zero_only or is_main_process():
            try:
                import wandb
            except ImportError as exc:
                raise ImportError(
                    "WandBLogger requires `wandb`. Install with `pip install wandb`."
                ) from exc
            self._wandb = wandb
            self.run = wandb.init(
                project=project,
                name=name,
                config=config,
                tags=list(tags) if tags else None,
                mode=mode,
                **init_kwargs,
            )

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        if self.run is not None:
            self.run.config.update(params, allow_val_change=True)

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        if self.run is None:
            return
        payload = _flatten_numeric(metrics, prefix=prefix)
        if payload:
            self.run.log(payload, step=step)

    def close(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None


class CompositeLogger(MetricLogger):
    """Fan-out logger forwarding calls to multiple `MetricLogger` backends."""

    def __init__(self, loggers: Sequence[MetricLogger]):
        self.loggers: List[MetricLogger] = list(loggers)

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        for lg in self.loggers:
            lg.log_hyperparams(params)

    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        for lg in self.loggers:
            lg.log_metrics(metrics, step=step, prefix=prefix)

    def flush(self) -> None:
        for lg in self.loggers:
            lg.flush()

    def close(self) -> None:
        for lg in self.loggers:
            lg.close()


def create_logger(
    log_dir: Optional[Union[str, Path]] = None,
    use_console: bool = True,
    use_jsonl: bool = True,
    use_tensorboard: bool = False,
    tb_dir: Optional[Union[str, Path]] = None,
    use_wandb: bool = False,
    wandb_project: str = "farai",
    wandb_run_name: Optional[str] = None,
    wandb_mode: Optional[str] = None,
) -> CompositeLogger:
    """Convenience factory constructing a multi-backend `CompositeLogger`."""
    backends: List[MetricLogger] = []
    if use_console:
        backends.append(ConsoleLogger())
    if log_dir is not None and use_jsonl:
        backends.append(JSONLLogger(Path(log_dir) / "metrics.jsonl"))
    if use_tensorboard:
        resolved_tb_dir = Path(tb_dir) if tb_dir is not None else (Path(log_dir) / "tensorboard" if log_dir is not None else None)
        if resolved_tb_dir is not None:
            backends.append(TensorBoardLogger(resolved_tb_dir))
    if use_wandb:
        backends.append(
            WandBLogger(project=wandb_project, name=wandb_run_name, mode=wandb_mode)
        )
    return CompositeLogger(backends)
