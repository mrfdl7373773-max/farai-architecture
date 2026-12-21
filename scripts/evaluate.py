"""
Evaluate a Farai checkpoint on Perplexity, Bits-Per-Byte, Top-1 Accuracy,
and optional Long-Context Rolling-Window Perplexity.

Example:
    python scripts/evaluate.py --model runs/tiny/final_model --data val.bin --seq-len 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _cli_utils import load_cli_tokenizer
from farai import (
    BinaryTokenDataset,
    FaraiDataCollator,
    FaraiForCausalLM,
    JSONLDataset,
    ParquetDataset,
    build_dataloader,
    evaluate_perplexity,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate FaraiForCausalLM.")
    p.add_argument("--model", type=Path, required=True, help="Saved Farai pretrained directory")
    p.add_argument("--data", type=Path, required=True, help="Evaluation .bin/.npy/.jsonl/.parquet")
    p.add_argument("--tokenizer", type=str, default=None, help="Optional tokenizer spec")
    p.add_argument("--text-field", type=str, default="text")
    p.add_argument("--bin-dtype", choices=("uint16", "uint32", "int64"), default="uint32")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaraiForCausalLM.from_pretrained(args.model, device=device).eval()
    tok = load_cli_tokenizer(args.tokenizer)

    suffixes = "".join(args.data.suffixes).lower()
    if suffixes.endswith(".bin") or suffixes.endswith(".npy"):
        ds = BinaryTokenDataset(args.data, seq_len=args.seq_len, dtype=args.bin_dtype, eos_token_id=model.config.special_tokens.eos_id)
    elif suffixes.endswith(".parquet"):
        ds = ParquetDataset(args.data, tokenizer=tok, text_key=args.text_field, max_length=args.seq_len + 1)
    else:
        ds = JSONLDataset(args.data, tokenizer=tok, text_key=args.text_field, max_length=args.seq_len + 1)

    loader = build_dataloader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collator=FaraiDataCollator(pad_id=model.config.special_tokens.pad_id),
    )

    metrics = evaluate_perplexity(
        model,
        loader,
        max_batches=args.max_batches,
        use_amp=(args.dtype != "fp32"),
        amp_dtype=(torch.bfloat16 if args.dtype == "bf16" else torch.float16),
        tokenizer=tok,
    )

    print(json.dumps(metrics.to_dict(), indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics.to_dict(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
