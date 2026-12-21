"""
Production Weight Serialization & Checkpointing Utilities for Farai.

Supports:
  - Single-file and multi-shard `.safetensors` export/import (Hugging Face
    `model.safetensors.index.json` format) for safe, zero-pickle model sharing.
  - Automatic deduplication of tied weights (e.g., `lm_head.weight` aliased to
    `embed_tokens.weight`) so `safetensors` never raises shared-tensor errors,
    with exact re-tying on load.
  - Graceful fallback to standard PyTorch `.bin` / `.pt` when `safetensors` is
    unavailable or `safe_serialization=False`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

SAFETENSORS_SINGLE_FILE = "model.safetensors"
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
PYTORCH_SINGLE_FILE = "pytorch_model.bin"
PYTORCH_INDEX_FILE = "pytorch_model.bin.index.json"


def has_safetensors() -> bool:
    try:
        import safetensors.torch  # noqa: F401
        return True
    except ImportError:
        return False


def parse_size_bytes(size: Union[int, str]) -> int:
    """Parse human-readable shard sizes like '5GB', '500MB', '2GiB', or int bytes."""
    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"max_shard_size must be positive, got {size}")
        return size
    text = str(size).strip().upper()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?", text)
    if not m:
        raise ValueError(f"Unrecognized size string: {size!r}")
    val = float(m.group(1))
    unit = m.group(2) or "B"
    mult = {
        "B": 1,
        "KB": 1000,
        "KIB": 1024,
        "MB": 1000**2,
        "MIB": 1024**2,
        "GB": 1000**3,
        "GIB": 1024**3,
        "TB": 1000**4,
        "TIB": 1024**4,
    }[unit]
    return max(1, int(val * mult))


def deduplicate_tied_state_dict(
    state_dict: Dict[str, Tensor],
    preferred_keys: Tuple[str, ...] = ("embed_tokens.weight", "model.embed_tokens.weight"),
) -> Tuple[Dict[str, Tensor], Dict[str, str]]:
    """
    Remove duplicate entries pointing to the same underlying tensor storage
    (such as tied `lm_head.weight` and `embed_tokens.weight`) so `safetensors`
    can serialize without raising a shared-memory error.

    Returns:
        deduped_state_dict: contiguous CPU-ready tensors with unique storage
        tied_aliases: mapping `{removed_key: canonical_key}` recorded in metadata
    """
    ptr_to_key: Dict[Tuple[int, Tuple[int, ...], int], str] = {}
    # Visit preferred canonical keys first so e.g. embed_tokens.weight is kept
    ordered_keys = [k for k in preferred_keys if k in state_dict] + [
        k for k in state_dict.keys() if k not in preferred_keys
    ]

    deduped: Dict[str, Tensor] = {}
    tied_aliases: Dict[str, str] = {}

    for key in ordered_keys:
        t = state_dict[key]
        # Identify true storage alias by (storage data_ptr, shape, storage_offset)
        storage_id = (
            t.untyped_storage().data_ptr(),
            tuple(t.shape),
            int(t.storage_offset()),
        )
        if storage_id in ptr_to_key:
            tied_aliases[key] = ptr_to_key[storage_id]
        else:
            ptr_to_key[storage_id] = key
            deduped[key] = t.detach().contiguous()

    return deduped, tied_aliases


def shard_state_dict(
    state_dict: Dict[str, Tensor],
    max_shard_size: Union[int, str] = "5GB",
) -> Tuple[List[Dict[str, Tensor]], int]:
    """Partition `state_dict` into size-bounded shards while keeping each tensor atomic."""
    limit = parse_size_bytes(max_shard_size)
    shards: List[Dict[str, Tensor]] = []
    current: Dict[str, Tensor] = {}
    cur_bytes = 0
    total_bytes = 0

    for k, v in state_dict.items():
        nbytes = v.numel() * v.element_size()
        total_bytes += nbytes
        if current and (cur_bytes + nbytes > limit):
            shards.append(current)
            current = {}
            cur_bytes = 0
        current[k] = v
        cur_bytes += nbytes

    if current or not shards:
        shards.append(current)

    return shards, total_bytes


def save_state_dict(
    state_dict: Dict[str, Tensor],
    save_directory: Union[str, Path],
    safe_serialization: bool = True,
    max_shard_size: Union[int, str] = "5GB",
    metadata: Optional[Dict[str, str]] = None,
    filename_prefix: str = "model",
) -> List[Path]:
    """
    Save a state dict into `save_directory` as single or sharded `.safetensors`
    (or PyTorch `.bin` if `safe_serialization=False`).
    """
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)

    use_safe = safe_serialization
    if use_safe and not has_safetensors():
        raise ImportError(
            "Saving in safetensors format requires the `safetensors` package. "
            "Install it with `pip install safetensors`, or pass `safe_serialization=False`."
        )

    deduped, tied_aliases = deduplicate_tied_state_dict(state_dict)
    # Move tensors to CPU without mutating live model parameters
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in deduped.items()}

    meta: Dict[str, str] = {"format": "pt"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    if tied_aliases:
        meta["farai_tied_aliases"] = json.dumps(tied_aliases)

    shards, total_bytes = shard_state_dict(cpu_sd, max_shard_size=max_shard_size)
    written: List[Path] = []

    if use_safe:
        from safetensors.torch import save_file

        if len(shards) == 1:
            out_path = save_dir / f"{filename_prefix}.safetensors"
            save_file(shards[0], str(out_path), metadata=meta)
            written.append(out_path)
        else:
            weight_map: Dict[str, str] = {}
            num_shards = len(shards)
            for idx, shard in enumerate(shards, start=1):
                fname = f"{filename_prefix}-{idx:05d}-of-{num_shards:05d}.safetensors"
                out_path = save_dir / fname
                save_file(shard, str(out_path), metadata=meta)
                written.append(out_path)
                for k in shard:
                    weight_map[k] = fname

            index_path = save_dir / f"{filename_prefix}.safetensors.index.json"
            index_obj = {
                "metadata": {
                    "total_size": total_bytes,
                    **({"farai_tied_aliases": tied_aliases} if tied_aliases else {}),
                },
                "weight_map": weight_map,
            }
            index_path.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
            written.append(index_path)
    else:
        if len(shards) == 1:
            fname = PYTORCH_SINGLE_FILE if filename_prefix == "model" else f"{filename_prefix}.bin"
            out_path = save_dir / fname
            torch.save(shards[0], out_path)
            written.append(out_path)
        else:
            weight_map = {}
            num_shards = len(shards)
            base = "pytorch_model" if filename_prefix == "model" else filename_prefix
            for idx, shard in enumerate(shards, start=1):
                fname = f"{base}-{idx:05d}-of-{num_shards:05d}.bin"
                out_path = save_dir / fname
                torch.save(shard, out_path)
                written.append(out_path)
                for k in shard:
                    weight_map[k] = fname
            index_path = save_dir / f"{base}.bin.index.json"
            index_obj = {
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            }
            index_path.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
            written.append(index_path)

    return written


def load_state_dict_from_dir(
    load_directory: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    filename_prefix: str = "model",
) -> Tuple[Dict[str, Tensor], Dict[str, str]]:
    """
    Auto-detect and load single or sharded `.safetensors` or `.bin` weights from
    `load_directory`. Also returns any `farai_tied_aliases` metadata if present.
    """
    load_dir = Path(load_directory)
    if load_dir.is_file():
        return _load_single_file(load_dir, device=device)

    st_single = load_dir / f"{filename_prefix}.safetensors"
    st_index = load_dir / f"{filename_prefix}.safetensors.index.json"
    pt_base = "pytorch_model" if filename_prefix == "model" else filename_prefix
    pt_single = load_dir / f"{pt_base}.bin"
    pt_index = load_dir / f"{pt_base}.bin.index.json"

    if st_single.exists():
        return _load_single_file(st_single, device=device)

    if st_index.exists():
        if not has_safetensors():
            raise ImportError(
                f"Found sharded safetensors at {st_index}, but `safetensors` is not installed. "
                "Install it with `pip install safetensors`."
            )
        from safetensors.torch import load_file

        index_data = json.loads(st_index.read_text(encoding="utf-8"))
        shard_files = sorted(set(index_data["weight_map"].values()))
        merged: Dict[str, Tensor] = {}
        for sf in shard_files:
            merged.update(load_file(str(load_dir / sf), device=str(device)))
        tied = index_data.get("metadata", {}).get("farai_tied_aliases", {})
        if isinstance(tied, str):
            tied = json.loads(tied)
        return merged, dict(tied)

    if pt_single.exists():
        return _load_single_file(pt_single, device=device)

    if pt_index.exists():
        index_data = json.loads(pt_index.read_text(encoding="utf-8"))
        shard_files = sorted(set(index_data["weight_map"].values()))
        merged = {}
        for sf in shard_files:
            merged.update(torch.load(load_dir / sf, map_location=device, weights_only=True))
        return merged, {}

    raise FileNotFoundError(
        f"No weights found in {load_dir} (checked {st_single.name}, {st_index.name}, "
        f"{pt_single.name}, {pt_index.name})."
    )


def _load_single_file(
    path: Path,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Dict[str, Tensor], Dict[str, str]]:
    if path.suffix == ".safetensors":
        if not has_safetensors():
            raise ImportError(
                f"Cannot load {path} without `safetensors`. Install via `pip install safetensors`."
            )
        from safetensors import safe_open
        from safetensors.torch import load_file

        tied: Dict[str, str] = {}
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            meta = f.metadata() or {}
            if "farai_tied_aliases" in meta:
                tied = json.loads(meta["farai_tied_aliases"])
        sd = load_file(str(path), device=str(device))
        return sd, tied

    sd = torch.load(path, map_location=device, weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    return sd, {}


def restore_tied_aliases(
    state_dict: Dict[str, Tensor],
    tied_aliases: Dict[str, str],
) -> Dict[str, Tensor]:
    """Re-populate aliased keys from their canonical tensor before `load_state_dict`."""
    if not tied_aliases:
        return state_dict
    out = dict(state_dict)
    for alias_key, canonical_key in tied_aliases.items():
        if alias_key not in out and canonical_key in out:
            out[alias_key] = out[canonical_key]
    return out
