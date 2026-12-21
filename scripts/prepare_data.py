"""
Tokenize JSONL / JSONL.GZ / Parquet / plain-text corpora into zero-copy
memory-mapped binary token shards (`train.bin`, `val.bin`) using ANY user
tokenizer (Hugging Face, tiktoken, SentencePiece, or `--tokenizer byte`).

Example:
    python scripts/prepare_data.py \
        --input data/corpus.jsonl \
        --output-dir data/shards \
        --tokenizer byte \
        --val-ratio 0.05
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Iterator, List

import numpy as np

from _cli_utils import load_cli_tokenizer
from farai.data import write_binary_tokens


def iter_texts(path: Path, text_field: str = "text") -> Iterator[str]:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=[text_field]):
            for val in batch.column(0).to_pylist():
                if val is not None:
                    yield str(val)
    elif suffixes.endswith(".jsonl.gz") or suffixes.endswith(".jsonl"):
        opener = gzip.open if suffixes.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if text_field in obj and obj[text_field] is not None:
                    yield str(obj[text_field])
    else:
        with open(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield s


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Farai binary token shards.")
    parser.add_argument("--input", type=Path, required=True, help="Input .jsonl/.jsonl.gz/.parquet/.txt")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for .bin shards")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="byte",
        help="Tokenizer spec: 'byte', 'hf:<repo>', 'tiktoken:<enc>', 'spm:<path>'",
    )
    parser.add_argument("--text-field", type=str, default="text", help="JSON/Parquet text column")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of docs for validation")
    parser.add_argument("--dtype", choices=("uint16", "uint32"), default="uint32")
    args = parser.parse_args()

    tok = load_cli_tokenizer(args.tokenizer)
    assert tok is not None
    eos_id = tok.eos_id if tok.eos_id is not None else 2

    train_tokens: List[int] = []
    val_tokens: List[int] = []
    val_every = int(round(1.0 / args.val_ratio)) if args.val_ratio > 0 else 0

    num_docs = 0
    for idx, text in enumerate(iter_texts(args.input, text_field=args.text_field)):
        ids = tok.encode(text)
        ids.append(eos_id)
        if val_every > 0 and (idx % val_every == 0):
            val_tokens.extend(ids)
        else:
            train_tokens.extend(ids)
        num_docs += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np_dtype = np.uint16 if args.dtype == "uint16" else np.uint32

    train_path = write_binary_tokens(train_tokens, args.output_dir / "train.bin", dtype=np_dtype)
    print(f"Wrote {len(train_tokens):,} train tokens -> {train_path} (from {num_docs:,} docs)")

    if val_tokens:
        val_path = write_binary_tokens(val_tokens, args.output_dir / "val.bin", dtype=np_dtype)
        print(f"Wrote {len(val_tokens):,} val tokens   -> {val_path}")


if __name__ == "__main__":
    main()
