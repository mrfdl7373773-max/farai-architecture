"""
Tokenizer-Agnostic Generation & Streaming CLI for Farai (`FaraiForCausalLM`).

Supports:
  - Real-time token/text streaming (`--stream`) with reasoning phase labels
  - Exact MTP Speculative Decoding (`--speculative`)
  - Zero-dependency INT8 / INT4 weight-only quantization (`--quantize int8|int4`)
  - Optional LoRA adapter loading (`--lora-adapter path/to/adapter`)
  - Any user tokenizer (`--tokenizer byte|hf:...|tiktoken:...|spm:...`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _cli_utils import load_cli_tokenizer
from farai import (
    FaraiConfig,
    FaraiEngine,
    FaraiForCausalLM,
    load_lora_adapter,
    merge_lora,
    quantize_model,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text with FaraiForCausalLM.")
    p.add_argument("--model", type=Path, default=None, help="Pretrained Farai directory (omit for tiny random demo)")
    p.add_argument("--lora-adapter", type=Path, default=None, help="Optional LoRA adapter directory")
    p.add_argument("--tokenizer", type=str, default="byte")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--effort", choices=("off", "low", "medium", "high"), default=None)
    p.add_argument("--max-think-tokens", type=int, default=None)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--speculative", action="store_true")
    p.add_argument("--quantize", choices=("none", "int8", "int4"), default="none")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_cli_tokenizer(args.tokenizer)
    assert tok is not None

    if args.model is not None:
        model = FaraiForCausalLM.from_pretrained(args.model, device=device).eval()
    else:
        model = FaraiForCausalLM(FaraiConfig.tiny()).to(device).eval()

    if args.lora_adapter is not None:
        load_lora_adapter(model, args.lora_adapter)
        merge_lora(model)

    if args.quantize != "none":
        quantize_model(model, bits=(8 if args.quantize == "int8" else 4))

    engine = FaraiEngine(model, tok, device=device, use_speculative=args.speculative)

    if args.stream:
        for ev in engine.stream_text(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            reasoning_effort=args.effort,
            max_think_tokens=args.max_think_tokens,
        ):
            if ev.text_delta:
                print(ev.text_delta, end="", flush=True)
        print()
    else:
        out = engine.generate_text(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            reasoning_effort=args.effort,
            max_think_tokens=args.max_think_tokens,
        )
        if out["thinking"]:
            print(f"[Thinking]\n{out['thinking']}\n")
        print(f"[Answer]\n{out['answer']}")


if __name__ == "__main__":
    main()
