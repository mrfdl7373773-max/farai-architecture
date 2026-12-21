"""
Production Dataset Readers for Farai:
  - `BinaryTokenDataset`: Zero-copy memory-mapped `.bin` / `.npy` pre-tokenized
    corpora (single file or sharded directory) with optional automatic
    EOS-delimited `document_ids` for cross-document isolation!
  - `JSONLDataset` & `StreamingJSONLDataset`: Random-access (lazy byte-offset
    indexed) and true streaming readers for `.jsonl` and `.jsonl.gz`, supporting
    pre-tokenized IDs, raw text, and SFT conversations with ANY user tokenizer.
  - `ParquetDataset` & `StreamingParquetDataset`: Columnar `.parquet` readers
    (single file or sharded directory) via optional `pyarrow`, with distributed
    rank + DataLoader worker sharding.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from ..config import FaraiSpecialTokens
from ..tokenizer import format_sft_conversation, wrap_tokenizer

PathLike = Union[str, Path]


def _resolve_files(paths: Union[PathLike, Sequence[PathLike]], suffixes: Tuple[str, ...]) -> List[Path]:
    if isinstance(paths, (str, Path)):
        raw_list = [Path(paths)]
    else:
        raw_list = [Path(p) for p in paths]

    resolved: List[Path] = []
    for p in raw_list:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and any(child.name.endswith(s) for s in suffixes):
                    resolved.append(child)
        elif p.is_file():
            resolved.append(p)
        else:
            # Support glob patterns
            parent = p.parent if str(p.parent) else Path(".")
            matches = sorted(parent.glob(p.name))
            resolved.extend(m for m in matches if m.is_file())
    if not resolved:
        raise FileNotFoundError(f"No matching files found for {paths!r} (expected {suffixes}).")
    return resolved


def _get_rank_and_world() -> Tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, max(1, world)


def _derive_document_ids_from_eos(token_ids: Tensor, eos_token_id: Optional[int]) -> Tensor:
    """
    Assign monotonically increasing document IDs inside a token window whenever
    the *previous* token was `eos_token_id`.
    """
    T = token_ids.shape[0]
    if eos_token_id is None or T == 0:
        return torch.zeros(T, dtype=torch.long)
    is_after_eos = torch.zeros(T, dtype=torch.long)
    if T > 1:
        is_after_eos[1:] = (token_ids[:-1] == eos_token_id).long()
    return is_after_eos.cumsum(dim=0)


# ======================================================================
# 1. Zero-Copy Memory-Mapped Binary Token Reader & Writer (.bin / .npy)
# ======================================================================


def write_binary_tokens(
    token_ids: Union[Sequence[int], np.ndarray, Tensor],
    path: PathLike,
    dtype: Union[str, np.dtype] = "uint32",
) -> Path:
    """
    Serialize a 1D stream of token IDs into a raw flat `.bin` (or `.npy` if
    path ends with `.npy`) file readable with zero-copy memmap.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(token_ids, Tensor):
        arr = token_ids.detach().cpu().numpy().astype(dtype, copy=False).reshape(-1)
    else:
        arr = np.asarray(token_ids, dtype=dtype).reshape(-1)

    if p.suffix == ".npy":
        np.save(p, arr)
    else:
        arr.tofile(p)
    return p


class BinaryTokenDataset(Dataset):
    """
    Zero-copy memory-mapped dataset over one or many flat `.bin` / `.npy`
    pre-tokenized token shards (nanoGPT / Megatron / LitData compatible).

    Requires NO tokenizer at training time and keeps RAM usage ~O(1) even on
    terabyte-scale corpora.
    """

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        seq_len: int,
        dtype: Union[str, np.dtype] = "uint32",
        stride: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        emit_document_ids: bool = True,
        mask_cross_doc_targets: bool = True,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        self.files = _resolve_files(paths, (".bin", ".npy"))
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        self.dtype = np.dtype(dtype)
        self.eos_token_id = eos_token_id
        self.emit_document_ids = emit_document_ids and (eos_token_id is not None)
        self.mask_cross_doc_targets = mask_cross_doc_targets

        self._shard_lengths: List[int] = []
        self._shard_windows: List[int] = []
        self._cum_windows: List[int] = []
        self._mmaps: Optional[List[np.ndarray]] = None

        total_w = 0
        for f in self.files:
            if f.suffix == ".npy":
                arr = np.load(f, mmap_mode="r")
                n_toks = int(arr.size)
            else:
                n_toks = f.stat().st_size // self.dtype.itemsize
            self._shard_lengths.append(n_toks)
            # Need seq_len + 1 tokens to form (input_ids, next-token targets)
            n_win = max(0, (n_toks - 1 - self.seq_len) // self.stride + 1) if n_toks >= self.seq_len + 1 else 0
            self._shard_windows.append(n_win)
            total_w += n_win
            self._cum_windows.append(total_w)

        self._total_windows = total_w

    def _ensure_mmaps(self) -> List[np.ndarray]:
        # Lazily open memmaps per DataLoader worker process (fork/spawn safe)
        if self._mmaps is None:
            mmaps: List[np.ndarray] = []
            for f in self.files:
                if f.suffix == ".npy":
                    mmaps.append(np.load(f, mmap_mode="r").reshape(-1))
                else:
                    mmaps.append(np.memmap(f, dtype=self.dtype, mode="r"))
            self._mmaps = mmaps
        return self._mmaps

    def __len__(self) -> int:
        return self._total_windows

    @property
    def total_tokens(self) -> int:
        return sum(self._shard_lengths)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if idx < 0:
            idx += self._total_windows
        if idx < 0 or idx >= self._total_windows:
            raise IndexError(idx)

        shard_idx = bisect.bisect_right(self._cum_windows, idx)
        prev_cum = 0 if shard_idx == 0 else self._cum_windows[shard_idx - 1]
        local_win = idx - prev_cum
        start = local_win * self.stride

        mm = self._ensure_mmaps()[shard_idx]
        chunk = np.asarray(mm[start : start + self.seq_len + 1], dtype=np.int64)
        input_ids = torch.from_numpy(chunk[:-1].copy())
        targets = torch.from_numpy(chunk[1:].copy())

        item: Dict[str, Tensor] = {
            "input_ids": input_ids,
            "targets": targets,
            "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
        }

        if self.emit_document_ids and self.eos_token_id is not None:
            doc_ids = _derive_document_ids_from_eos(input_ids, self.eos_token_id)
            item["document_ids"] = doc_ids
            if self.mask_cross_doc_targets:
                # An EOS token should NOT predict the BOS/first token of the next document
                is_eos = input_ids == self.eos_token_id
                targets = targets.masked_fill(is_eos, -100)
                item["targets"] = targets

        return item


# ======================================================================
# Shared Record-to-Tokens Converter (Tokenizer-Agnostic)
# ======================================================================


def _record_to_sample(
    record: Dict[str, Any],
    tokenizer: Optional[Any] = None,
    special_tokens: Optional[FaraiSpecialTokens] = None,
    text_key: str = "text",
    tokens_key: str = "input_ids",
    targets_key: str = "targets",
    messages_key: str = "messages",
    prompt_key: str = "prompt",
    response_key: str = "response",
    max_length: Optional[int] = None,
    add_bos: bool = False,
    add_eos: bool = True,
    media_loader: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Convert a JSONL/Parquet dict record into a Farai sample dict.
    Supports:
      1. Pre-tokenized `{"input_ids": [...], optional "targets"/"labels": [...]}`
      2. Chat SFT `{"messages": [...]}`
      3. Prompt/Response SFT `{"prompt": ..., "response": ..., optional "thinking": ...}`
      4. Raw text `{"text": "..."}`
    """
    out: Dict[str, Any] = {}

    if tokens_key in record and record[tokens_key] is not None:
        ids = [int(x) for x in record[tokens_key]]
        tgt_raw = record.get(targets_key, record.get("labels"))
        if max_length is not None:
            ids = ids[:max_length]
        out["input_ids"] = torch.tensor(ids, dtype=torch.long)
        if tgt_raw is not None:
            tgts = [int(x) for x in tgt_raw]
            if max_length is not None:
                tgts = tgts[:max_length]
            out["targets"] = torch.tensor(tgts, dtype=torch.long)
        if "document_ids" in record and record["document_ids"] is not None:
            dids = [int(x) for x in record["document_ids"]]
            if max_length is not None:
                dids = dids[:max_length]
            out["document_ids"] = torch.tensor(dids, dtype=torch.long)
    elif messages_key in record and record[messages_key] is not None:
        if tokenizer is None:
            raise ValueError(
                f"Record contains `{messages_key}` text but no `tokenizer` was provided."
            )
        sp = special_tokens or FaraiSpecialTokens()
        fmt = format_sft_conversation(
            record[messages_key],
            tokenizer=tokenizer,
            special_tokens=sp,
            add_bos=add_bos,
            add_eos=add_eos,
        )
        ids, tgts = fmt.input_ids, fmt.targets
        if max_length is not None:
            ids = ids[:max_length]
            tgts = tgts[:max_length]
        out["input_ids"] = torch.tensor(ids, dtype=torch.long)
        out["targets"] = torch.tensor(tgts, dtype=torch.long)
    elif prompt_key in record and response_key in record:
        if tokenizer is None:
            raise ValueError(
                f"Record contains `{prompt_key}`/`{response_key}` text but no `tokenizer` was provided."
            )
        sp = special_tokens or FaraiSpecialTokens()
        msgs = [
            {"role": "user", "content": str(record[prompt_key])},
            {
                "role": "assistant",
                "content": str(record[response_key]),
                **({"thinking": str(record["thinking"])} if record.get("thinking") else {}),
            },
        ]
        fmt = format_sft_conversation(
            msgs,
            tokenizer=tokenizer,
            special_tokens=sp,
            add_bos=add_bos,
            add_eos=add_eos,
        )
        ids, tgts = fmt.input_ids, fmt.targets
        if max_length is not None:
            ids = ids[:max_length]
            tgts = tgts[:max_length]
        out["input_ids"] = torch.tensor(ids, dtype=torch.long)
        out["targets"] = torch.tensor(tgts, dtype=torch.long)
    elif text_key in record and record[text_key] is not None:
        if tokenizer is None:
            raise ValueError(
                f"Record contains raw `{text_key}` but no `tokenizer` was provided. "
                "Supply any tokenizer (HF, tiktoken, SentencePiece, custom) or pre-tokenized `input_ids`."
            )
        adapter = wrap_tokenizer(tokenizer)
        ids = adapter.encode(str(record[text_key]), add_bos=add_bos, add_eos=add_eos)
        if max_length is not None:
            ids = ids[:max_length]
        out["input_ids"] = torch.tensor(ids, dtype=torch.long)
    else:
        raise KeyError(
            f"Record has none of expected keys ({tokens_key!r}, {messages_key!r}, "
            f"{prompt_key!r}/{response_key!r}, {text_key!r}): got {list(record.keys())}"
        )

    if "reasoning_effort" in record and record["reasoning_effort"] is not None:
        out["reasoning_effort"] = record["reasoning_effort"]

    if media_loader is not None:
        extra_media = media_loader(record)
        if extra_media:
            out.update(extra_media)
    else:
        for mk in ("images", "videos", "audio"):
            if mk in record and record[mk] is not None:
                out[mk] = record[mk]

    return out


# ======================================================================
# 2. JSONL Readers (Random-Access Lazy Indexed + Distributed Streaming)
# ======================================================================


class JSONLDataset(Dataset):
    """
    Memory-efficient random-access dataset for `.jsonl` (and `.jsonl.gz`) files.
    For uncompressed `.jsonl`, builds a lightweight byte-offset index so RAM stays
    tiny even for multi-gigabyte datasets.
    """

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        tokenizer: Optional[Any] = None,
        special_tokens: Optional[FaraiSpecialTokens] = None,
        text_key: str = "text",
        tokens_key: str = "input_ids",
        targets_key: str = "targets",
        messages_key: str = "messages",
        max_length: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = True,
        media_loader: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        self.files = _resolve_files(paths, (".jsonl", ".jsonl.gz", ".ndjson"))
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None
        self.special_tokens = special_tokens
        self.text_key = text_key
        self.tokens_key = tokens_key
        self.targets_key = targets_key
        self.messages_key = messages_key
        self.max_length = max_length
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.media_loader = media_loader

        # Index: either (file_idx, byte_offset) for plain JSONL, or cached line strings for .gz
        self._index: List[Tuple[int, int]] = []
        self._gz_records: Optional[List[str]] = None

        has_gz = any(f.name.endswith(".gz") for f in self.files)
        if has_gz:
            self._gz_records = []
            for f in self.files:
                opener = gzip.open if f.name.endswith(".gz") else open
                with opener(f, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if s:
                            self._gz_records.append(s)
        else:
            for f_idx, f in enumerate(self.files):
                with open(f, "rb") as fh:
                    while True:
                        pos = fh.tell()
                        line = fh.readline()
                        if not line:
                            break
                        if line.strip():
                            self._index.append((f_idx, pos))

    def __len__(self) -> int:
        return len(self._gz_records) if self._gz_records is not None else len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._gz_records is not None:
            record = json.loads(self._gz_records[idx])
        else:
            f_idx, offset = self._index[idx]
            with open(self.files[f_idx], "rb") as fh:
                fh.seek(offset)
                raw_line = fh.readline().decode("utf-8")
            record = json.loads(raw_line)

        return _record_to_sample(
            record,
            tokenizer=self.tokenizer,
            special_tokens=self.special_tokens,
            text_key=self.text_key,
            tokens_key=self.tokens_key,
            targets_key=self.targets_key,
            messages_key=self.messages_key,
            max_length=self.max_length,
            add_bos=self.add_bos,
            add_eos=self.add_eos,
            media_loader=self.media_loader,
        )


class StreamingJSONLDataset(IterableDataset):
    """
    Zero-index streaming `.jsonl` / `.jsonl.gz` reader with automatic sharding
    across distributed ranks and PyTorch DataLoader workers, plus optional
    reservoir shuffle buffer.
    """

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        tokenizer: Optional[Any] = None,
        special_tokens: Optional[FaraiSpecialTokens] = None,
        text_key: str = "text",
        tokens_key: str = "input_ids",
        targets_key: str = "targets",
        messages_key: str = "messages",
        max_length: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = True,
        shuffle_buffer_size: int = 0,
        seed: int = 42,
        media_loader: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        super().__init__()
        self.files = _resolve_files(paths, (".jsonl", ".jsonl.gz", ".ndjson"))
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None
        self.special_tokens = special_tokens
        self.text_key = text_key
        self.tokens_key = tokens_key
        self.targets_key = targets_key
        self.messages_key = messages_key
        self.max_length = max_length
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.shuffle_buffer_size = max(0, int(shuffle_buffer_size))
        self.seed = int(seed)
        self.epoch = 0
        self.media_loader = media_loader

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _raw_stream(self) -> Iterator[Dict[str, Any]]:
        rank, world = _get_rank_and_world()
        worker = get_worker_info()
        w_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1

        global_worker_id = rank * n_workers + w_id
        total_workers = world * n_workers

        files = list(self.files)
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle_buffer_size > 0 and len(files) > 1:
            rng.shuffle(files)

        line_counter = 0
        for f in files:
            opener = gzip.open if f.name.endswith(".gz") else open
            with opener(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    if (line_counter % total_workers) == global_worker_id:
                        yield _record_to_sample(
                            json.loads(s),
                            tokenizer=self.tokenizer,
                            special_tokens=self.special_tokens,
                            text_key=self.text_key,
                            tokens_key=self.tokens_key,
                            targets_key=self.targets_key,
                            messages_key=self.messages_key,
                            max_length=self.max_length,
                            add_bos=self.add_bos,
                            add_eos=self.add_eos,
                            media_loader=self.media_loader,
                        )
                    line_counter += 1

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        stream = self._raw_stream()
        if self.shuffle_buffer_size <= 1:
            yield from stream
            return
        rng = random.Random(self.seed + self.epoch + 1009)
        buf: List[Dict[str, Any]] = []
        for item in stream:
            buf.append(item)
            if len(buf) >= self.shuffle_buffer_size:
                j = rng.randrange(len(buf))
                buf[j], buf[-1] = buf[-1], buf[j]
                yield buf.pop()
        rng.shuffle(buf)
        yield from buf


# ======================================================================
# 3. Parquet Readers (Optional `pyarrow`, Map-Style + Distributed Streaming)
# ======================================================================


def _import_pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
        return pq
    except ImportError as exc:
        raise ImportError(
            "Reading Parquet files requires `pyarrow`. Install it with `pip install pyarrow` "
            "(or `pip install farai[data]`)."
        ) from exc


class ParquetDataset(Dataset):
    """
    Random-access Parquet dataset over a single `.parquet` file or a sharded
    directory, supporting pre-tokenized IDs, raw text, or SFT messages.
    """

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        tokenizer: Optional[Any] = None,
        special_tokens: Optional[FaraiSpecialTokens] = None,
        columns: Optional[List[str]] = None,
        text_key: str = "text",
        tokens_key: str = "input_ids",
        targets_key: str = "targets",
        messages_key: str = "messages",
        max_length: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = True,
        media_loader: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        pq = _import_pyarrow_parquet()
        self.files = _resolve_files(paths, (".parquet", ".pq"))
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None
        self.special_tokens = special_tokens
        self.columns = columns
        self.text_key = text_key
        self.tokens_key = tokens_key
        self.targets_key = targets_key
        self.messages_key = messages_key
        self.max_length = max_length
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.media_loader = media_loader

        self._row_counts: List[int] = []
        self._cum_rows: List[int] = []
        total = 0
        for f in self.files:
            meta = pq.read_metadata(f)
            total += int(meta.num_rows)
            self._row_counts.append(int(meta.num_rows))
            self._cum_rows.append(total)
        self._total_rows = total
        self._cached_file_idx: int = -1
        self._cached_table: Any = None

    def __len__(self) -> int:
        return self._total_rows

    def _get_table(self, file_idx: int):
        if self._cached_file_idx != file_idx:
            pq = _import_pyarrow_parquet()
            self._cached_table = pq.read_table(self.files[file_idx], columns=self.columns)
            self._cached_file_idx = file_idx
        return self._cached_table

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += self._total_rows
        if idx < 0 or idx >= self._total_rows:
            raise IndexError(idx)
        file_idx = bisect.bisect_right(self._cum_rows, idx)
        prev = 0 if file_idx == 0 else self._cum_rows[file_idx - 1]
        local_row = idx - prev

        table = self._get_table(file_idx)
        record = {col: table[col][local_row].as_py() for col in table.column_names}
        return _record_to_sample(
            record,
            tokenizer=self.tokenizer,
            special_tokens=self.special_tokens,
            text_key=self.text_key,
            tokens_key=self.tokens_key,
            targets_key=self.targets_key,
            messages_key=self.messages_key,
            max_length=self.max_length,
            add_bos=self.add_bos,
            add_eos=self.add_eos,
            media_loader=self.media_loader,
        )


class StreamingParquetDataset(IterableDataset):
    """
    Row-group streaming Parquet reader with distributed rank + worker sharding.
    """

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        tokenizer: Optional[Any] = None,
        special_tokens: Optional[FaraiSpecialTokens] = None,
        columns: Optional[List[str]] = None,
        batch_size: int = 1024,
        text_key: str = "text",
        tokens_key: str = "input_ids",
        targets_key: str = "targets",
        messages_key: str = "messages",
        max_length: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = True,
        media_loader: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        super().__init__()
        _import_pyarrow_parquet()
        self.files = _resolve_files(paths, (".parquet", ".pq"))
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None
        self.special_tokens = special_tokens
        self.columns = columns
        self.batch_size = max(1, int(batch_size))
        self.text_key = text_key
        self.tokens_key = tokens_key
        self.targets_key = targets_key
        self.messages_key = messages_key
        self.max_length = max_length
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.media_loader = media_loader

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        pq = _import_pyarrow_parquet()
        rank, world = _get_rank_and_world()
        worker = get_worker_info()
        w_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1
        global_worker = rank * n_workers + w_id
        total_workers = world * n_workers

        row_counter = 0
        for f in self.files:
            pf = pq.ParquetFile(f)
            for rb in pf.iter_batches(batch_size=self.batch_size, columns=self.columns):
                rows = rb.to_pylist()
                for rec in rows:
                    if (row_counter % total_workers) == global_worker:
                        yield _record_to_sample(
                            rec,
                            tokenizer=self.tokenizer,
                            special_tokens=self.special_tokens,
                            text_key=self.text_key,
                            tokens_key=self.tokens_key,
                            targets_key=self.targets_key,
                            messages_key=self.messages_key,
                            max_length=self.max_length,
                            add_bos=self.add_bos,
                            add_eos=self.add_eos,
                            media_loader=self.media_loader,
                        )
                    row_counter += 1
