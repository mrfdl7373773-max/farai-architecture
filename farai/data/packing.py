"""
True Sequence Packing with Document-Boundary Isolation for Farai.

Eliminates padding waste (pushing GPU token utilization toward ~99%) WITHOUT
cross-document attention contamination:
  - Emits `document_ids` so `FaraiForCausalLM` enforces strict block-diagonal
    attention (`q_doc == k_doc`) AND resets 3D M-RoPE positions to 0 at every
    document boundary (including inside the Multi-Step MTP Drafter!).
  - Supports TWO production modes:
      1. `strategy="stream"` (Pretraining): packs a continuous stream of
         documents into exact `seq_len` chunks with `-100` target masking at
         document transitions.
      2. `strategy="first_fit"` (SFT / Instruction Tuning): Best-Fit-Decreasing
         bin-packing that packs complete variable-length conversations together
         without splitting SFT answers mid-response, preserving each sample's
         prompt `-100` target mask!
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset


def _extract_ids_and_targets(
    sample: Union[Sequence[int], Tensor, Dict[str, Any]],
    eos_id: Optional[int] = None,
    ignore_index: int = -100,
) -> Tuple[List[int], List[int]]:
    """
    Normalize a raw token sequence or dict sample into aligned
    `(input_ids, targets)` lists of equal length.
    """
    if isinstance(sample, dict):
        raw_ids = sample["input_ids"]
        ids = raw_ids.tolist() if isinstance(raw_ids, Tensor) else [int(x) for x in raw_ids]
        raw_tgt = sample.get("targets", sample.get("labels"))
        if raw_tgt is not None:
            tgts = raw_tgt.tolist() if isinstance(raw_tgt, Tensor) else [int(x) for x in raw_tgt]
            n = min(len(ids), len(tgts))
            return ids[:n], tgts[:n]
    elif isinstance(sample, Tensor):
        ids = sample.reshape(-1).tolist()
    else:
        ids = [int(x) for x in sample]

    if eos_id is not None and (not ids or ids[-1] != eos_id):
        ids = ids + [eos_id]

    if len(ids) <= 1:
        return ids, [ignore_index] * len(ids)

    # Standard causal shift: input_ids[t] predicts ids[t+1]; last token predicts ignore_index
    return ids[:-1], ids[1:]


def pack_token_sequences(
    samples: Sequence[Union[Sequence[int], Tensor, Dict[str, Any]]],
    seq_len: int,
    pad_id: int = 0,
    eos_id: Optional[int] = None,
    ignore_index: int = -100,
    strategy: Literal["first_fit", "stream"] = "first_fit",
    drop_remainder: bool = False,
) -> List[Dict[str, Tensor]]:
    """
    Pack a collection of variable-length sequences into fixed `seq_len` blocks
    with exact `input_ids`, `targets`, `attention_mask`, and `document_ids`.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    if strategy == "stream":
        return _pack_stream(
            samples=samples,
            seq_len=seq_len,
            pad_id=pad_id,
            eos_id=eos_id,
            ignore_index=ignore_index,
            drop_remainder=drop_remainder,
        )
    if strategy == "first_fit":
        return _pack_first_fit(
            samples=samples,
            seq_len=seq_len,
            pad_id=pad_id,
            eos_id=eos_id,
            ignore_index=ignore_index,
        )
    raise ValueError(f"Unknown packing strategy: {strategy!r}; expected 'first_fit' or 'stream'.")


def _pack_stream(
    samples: Iterable[Union[Sequence[int], Tensor, Dict[str, Any]]],
    seq_len: int,
    pad_id: int,
    eos_id: Optional[int],
    ignore_index: int,
    drop_remainder: bool,
) -> List[Dict[str, Tensor]]:
    blocks: List[Dict[str, Tensor]] = []
    buf_ids: List[int] = []
    buf_tgts: List[int] = []
    buf_docs: List[int] = []
    cur_doc = 0

    for sample in samples:
        ids, tgts = _extract_ids_and_targets(sample, eos_id=eos_id, ignore_index=ignore_index)
        if not ids:
            continue
        buf_ids.extend(ids)
        buf_tgts.extend(tgts)
        buf_docs.extend([cur_doc] * len(ids))
        cur_doc += 1

        while len(buf_ids) >= seq_len:
            b_ids = buf_ids[:seq_len]
            b_tgts = buf_tgts[:seq_len]
            b_docs = _renumber_docs(buf_docs[:seq_len])
            blocks.append(
                {
                    "input_ids": torch.tensor(b_ids, dtype=torch.long),
                    "targets": torch.tensor(b_tgts, dtype=torch.long),
                    "attention_mask": torch.ones(seq_len, dtype=torch.bool),
                    "document_ids": torch.tensor(b_docs, dtype=torch.long),
                }
            )
            buf_ids = buf_ids[seq_len:]
            buf_tgts = buf_tgts[seq_len:]
            buf_docs = buf_docs[seq_len:]

    if buf_ids and not drop_remainder:
        rem = len(buf_ids)
        pad_n = seq_len - rem
        b_docs = _renumber_docs(buf_docs) + [-1] * pad_n
        blocks.append(
            {
                "input_ids": torch.tensor(buf_ids + [pad_id] * pad_n, dtype=torch.long),
                "targets": torch.tensor(buf_tgts + [ignore_index] * pad_n, dtype=torch.long),
                "attention_mask": torch.tensor([True] * rem + [False] * pad_n, dtype=torch.bool),
                "document_ids": torch.tensor(b_docs, dtype=torch.long),
            }
        )
    return blocks


def _pack_first_fit(
    samples: Sequence[Union[Sequence[int], Tensor, Dict[str, Any]]],
    seq_len: int,
    pad_id: int,
    eos_id: Optional[int],
    ignore_index: int,
) -> List[Dict[str, Tensor]]:
    """
    First-Fit-Decreasing (FFD) bin packing: preserves complete SFT examples
    together in minimal bins without splitting responses across packs.
    """
    items: List[Tuple[List[int], List[int]]] = []
    for sample in samples:
        ids, tgts = _extract_ids_and_targets(sample, eos_id=eos_id, ignore_index=ignore_index)
        if not ids:
            continue
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            tgts = tgts[:seq_len]
        items.append((ids, tgts))

    # Sort descending by length for tight FFD packing
    items.sort(key=lambda pair: len(pair[0]), reverse=True)

    # Each bin stores (ids, tgts, doc_ids, next_doc_id)
    bins: List[Tuple[List[int], List[int], List[int], int]] = []
    for ids, tgts in items:
        L = len(ids)
        placed = False
        for idx, (b_ids, b_tgts, b_docs, next_doc) in enumerate(bins):
            if len(b_ids) + L <= seq_len:
                b_ids.extend(ids)
                b_tgts.extend(tgts)
                b_docs.extend([next_doc] * L)
                bins[idx] = (b_ids, b_tgts, b_docs, next_doc + 1)
                placed = True
                break
        if not placed:
            bins.append((list(ids), list(tgts), [0] * L, 1))

    packed: List[Dict[str, Tensor]] = []
    for b_ids, b_tgts, b_docs, _ in bins:
        valid_len = len(b_ids)
        pad_n = seq_len - valid_len
        packed.append(
            {
                "input_ids": torch.tensor(b_ids + [pad_id] * pad_n, dtype=torch.long),
                "targets": torch.tensor(b_tgts + [ignore_index] * pad_n, dtype=torch.long),
                "attention_mask": torch.tensor([True] * valid_len + [False] * pad_n, dtype=torch.bool),
                "document_ids": torch.tensor(b_docs + [-1] * pad_n, dtype=torch.long),
            }
        )
    return packed


def _renumber_docs(doc_ids: List[int]) -> List[int]:
    """Renumber document IDs within a packed block to contiguous 0, 1, 2, ..."""
    mapping: Dict[int, int] = {}
    out: List[int] = []
    for d in doc_ids:
        if d < 0:
            out.append(-1)
        else:
            if d not in mapping:
                mapping[d] = len(mapping)
            out.append(mapping[d])
    return out


class PackedSequenceDataset(Dataset):
    """
    Map-style packed dataset wrapping any finite sequence or `Dataset`.
    """

    def __init__(
        self,
        source: Sequence[Any],
        seq_len: int,
        pad_id: int = 0,
        eos_id: Optional[int] = None,
        ignore_index: int = -100,
        strategy: Literal["first_fit", "stream"] = "first_fit",
        drop_remainder: bool = False,
    ):
        self.seq_len = int(seq_len)
        self.blocks = pack_token_sequences(
            samples=source,
            seq_len=seq_len,
            pad_id=pad_id,
            eos_id=eos_id,
            ignore_index=ignore_index,
            strategy=strategy,
            drop_remainder=drop_remainder,
        )

    @property
    def packing_efficiency(self) -> float:
        """Fraction of non-padding tokens across all packed blocks (ideal -> 1.0)."""
        if not self.blocks:
            return 0.0
        valid = sum(int(b["attention_mask"].sum().item()) for b in self.blocks)
        total = len(self.blocks) * self.seq_len
        return valid / float(max(1, total))

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        return self.blocks[idx]


class StreamingPackedDataset(IterableDataset):
    """
    Zero-RAM streaming sequence packer wrapping any `IterableDataset` or generator.
    Yields exact `seq_len` packed blocks with `document_ids` on the fly!
    """

    def __init__(
        self,
        source: Iterable[Any],
        seq_len: int,
        pad_id: int = 0,
        eos_id: Optional[int] = None,
        ignore_index: int = -100,
        drop_remainder: bool = True,
    ):
        super().__init__()
        self.source = source
        self.seq_len = int(seq_len)
        self.pad_id = int(pad_id)
        self.eos_id = eos_id
        self.ignore_index = int(ignore_index)
        self.drop_remainder = drop_remainder

    def __iter__(self) -> Iterator[Dict[str, Tensor]]:
        buf_ids: List[int] = []
        buf_tgts: List[int] = []
        buf_docs: List[int] = []
        cur_doc = 0

        for sample in self.source:
            ids, tgts = _extract_ids_and_targets(
                sample, eos_id=self.eos_id, ignore_index=self.ignore_index
            )
            if not ids:
                continue
            buf_ids.extend(ids)
            buf_tgts.extend(tgts)
            buf_docs.extend([cur_doc] * len(ids))
            cur_doc += 1

            while len(buf_ids) >= self.seq_len:
                yield {
                    "input_ids": torch.tensor(buf_ids[: self.seq_len], dtype=torch.long),
                    "targets": torch.tensor(buf_tgts[: self.seq_len], dtype=torch.long),
                    "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
                    "document_ids": torch.tensor(_renumber_docs(buf_docs[: self.seq_len]), dtype=torch.long),
                }
                buf_ids = buf_ids[self.seq_len :]
                buf_tgts = buf_tgts[self.seq_len :]
                buf_docs = buf_docs[self.seq_len :]

        if buf_ids and not self.drop_remainder:
            rem = len(buf_ids)
            pad_n = self.seq_len - rem
            yield {
                "input_ids": torch.tensor(buf_ids + [self.pad_id] * pad_n, dtype=torch.long),
                "targets": torch.tensor(buf_tgts + [self.ignore_index] * pad_n, dtype=torch.long),
                "attention_mask": torch.tensor([True] * rem + [False] * pad_n, dtype=torch.bool),
                "document_ids": torch.tensor(_renumber_docs(buf_docs) + [-1] * pad_n, dtype=torch.long),
            }
