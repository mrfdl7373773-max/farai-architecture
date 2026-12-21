"""
Production Data Collators & Distributed-Aware DataLoader Factory for Farai.

Supports:
  - Right-padding (pretraining / SFT) and Left-padding (batched generation)
  - `pad_to_multiple_of` (e.g. 8, 16, 64) for Tensor Core alignment
  - Automatic causal target shifting (or passthrough of pre-shifted SFT targets)
  - `document_ids` collation for packed sequences
  - Heterogeneous multimodal (`images`, `videos`, `audio`) batch assembly
  - Automatic `DistributedSampler` wiring for DDP / FSDP
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset


def _to_1d_long(x: Union[Tensor, Sequence[int]]) -> Tensor:
    if isinstance(x, Tensor):
        return x.detach().to(dtype=torch.long).reshape(-1)
    return torch.tensor(list(x), dtype=torch.long)


@dataclass
class FaraiDataCollator:
    """
    Universal batch collator producing kwargs directly accepted by
    `FaraiForCausalLM.forward(...)` and `FaraiTrainer.train_step(...)`.
    """

    pad_id: int = 0
    ignore_index: int = -100
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    padding_side: Literal["right", "left"] = "right"
    return_targets: bool = True
    shift_targets_if_missing: bool = True

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        B = len(features)
        ids_list: List[Tensor] = []
        tgts_list: List[Optional[Tensor]] = []
        docs_list: List[Optional[Tensor]] = []
        mask_list: List[Optional[Tensor]] = []

        has_any_docs = False
        has_any_images = any(f.get("images") is not None for f in features)
        has_any_videos = any(f.get("videos") is not None for f in features)
        has_any_audio = any(f.get("audio") is not None for f in features)

        for feat in features:
            ids = _to_1d_long(feat["input_ids"])
            raw_tgt = feat.get("targets", feat.get("labels"))
            raw_doc = feat.get("document_ids")
            raw_mask = feat.get("attention_mask")

            if raw_tgt is not None:
                tgt = _to_1d_long(raw_tgt)
            elif self.return_targets and self.shift_targets_if_missing:
                # Derive next-token targets by shifting left by 1
                if ids.numel() >= 2:
                    tgt = ids[1:].clone()
                    ids = ids[:-1]
                    if raw_doc is not None:
                        raw_doc = _to_1d_long(raw_doc)[:-1]
                    if raw_mask is not None:
                        raw_mask = _to_1d_long(raw_mask)[:-1]
                else:
                    tgt = torch.full_like(ids, self.ignore_index)
            else:
                tgt = None

            if self.max_length is not None and ids.numel() > self.max_length:
                ids = ids[: self.max_length]
                if tgt is not None:
                    tgt = tgt[: self.max_length]
                if raw_doc is not None:
                    raw_doc = _to_1d_long(raw_doc)[: self.max_length]
                if raw_mask is not None:
                    raw_mask = _to_1d_long(raw_mask)[: self.max_length]

            if raw_doc is not None:
                has_any_docs = True
                docs_list.append(_to_1d_long(raw_doc))
            else:
                docs_list.append(None)

            mask_list.append(
                raw_mask.to(dtype=torch.bool).reshape(-1)
                if isinstance(raw_mask, Tensor)
                else (torch.tensor(list(raw_mask), dtype=torch.bool) if raw_mask is not None else None)
            )
            ids_list.append(ids)
            tgts_list.append(tgt)

        max_len = max(1, max(t.numel() for t in ids_list))
        if self.pad_to_multiple_of is not None and self.pad_to_multiple_of > 1:
            max_len = int(math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of)

        input_ids = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.bool)
        targets = (
            torch.full((B, max_len), self.ignore_index, dtype=torch.long)
            if self.return_targets and any(t is not None for t in tgts_list)
            else None
        )
        document_ids = (
            torch.full((B, max_len), -1, dtype=torch.long) if has_any_docs else None
        )

        for b in range(B):
            L = ids_list[b].numel()
            if L == 0:
                continue
            start = 0 if self.padding_side == "right" else (max_len - L)
            end = start + L
            input_ids[b, start:end] = ids_list[b]
            if mask_list[b] is not None:
                m_len = min(L, mask_list[b].numel())
                attention_mask[b, start : start + m_len] = mask_list[b][:m_len]
            else:
                attention_mask[b, start:end] = True
            if targets is not None and tgts_list[b] is not None:
                t_len = min(L, tgts_list[b].numel())
                targets[b, start : start + t_len] = tgts_list[b][:t_len]
            if document_ids is not None:
                if docs_list[b] is not None:
                    d_len = min(L, docs_list[b].numel())
                    document_ids[b, start : start + d_len] = docs_list[b][:d_len]
                else:
                    document_ids[b, start:end] = 0

        batch: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if targets is not None:
            batch["targets"] = targets
        if document_ids is not None:
            batch["document_ids"] = document_ids

        # Assemble heterogeneous multimodal lists (List[List[Tensor]]) when present
        if has_any_images:
            batch["images"] = [_norm_media_item(f.get("images")) for f in features]
        if has_any_videos:
            batch["videos"] = [_norm_media_item(f.get("videos")) for f in features]
        if has_any_audio:
            batch["audio"] = [_norm_media_item(f.get("audio")) for f in features]

        efforts = [f.get("reasoning_effort") for f in features if f.get("reasoning_effort") is not None]
        if efforts:
            batch["reasoning_effort"] = efforts[0]

        return batch


def _norm_media_item(val: Any) -> List[Tensor]:
    if val is None:
        return []
    if isinstance(val, Tensor):
        return [val]
    return list(val)


class FaraiSFTCollator(FaraiDataCollator):
    """
    Convenience alias of `FaraiDataCollator` pre-configured for SFT & multimodal
    instruction tuning (right-padded, preserves prompt `-100` masks).
    """

    def __init__(
        self,
        pad_id: int = 0,
        ignore_index: int = -100,
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = 8,
        default_reasoning_effort: Optional[str] = None,
    ):
        super().__init__(
            pad_id=pad_id,
            ignore_index=ignore_index,
            max_length=max_length,
            pad_to_multiple_of=pad_to_multiple_of,
            padding_side="right",
            return_targets=True,
            shift_targets_if_missing=True,
        )
        self.default_reasoning_effort = default_reasoning_effort

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        batch = super().__call__(features)
        if self.default_reasoning_effort is not None and "reasoning_effort" not in batch:
            batch["reasoning_effort"] = self.default_reasoning_effort
        return batch


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset: Union[Dataset, IterableDataset],
    batch_size: int,
    collator: Optional[Callable[[Sequence[Dict[str, Any]]], Dict[str, Any]]] = None,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
    distributed: Optional[bool] = None,
    seed: int = 42,
    pad_id: int = 0,
    pad_to_multiple_of: Optional[int] = None,
) -> DataLoader:
    """
    Build a production `DataLoader` with automatic `DistributedSampler` for
    map-style datasets under DDP/FSDP, worker seeding, and `FaraiDataCollator`.
    """
    if collator is None:
        collator = FaraiDataCollator(pad_id=pad_id, pad_to_multiple_of=pad_to_multiple_of)

    is_iterable = isinstance(dataset, IterableDataset)
    is_dist = (
        distributed
        if distributed is not None
        else (torch.distributed.is_available() and torch.distributed.is_initialized())
    )

    sampler = None
    eff_shuffle = shuffle
    if is_iterable:
        eff_shuffle = False
    elif is_dist:
        sampler = DistributedSampler(
            dataset,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        eff_shuffle = False

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    gen = torch.Generator()
    gen.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=eff_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=gen if not is_iterable else None,
    )
