"""
Export a `FaraiForCausalLM` checkpoint (with optional LoRA adapter merge)
to a complete Hugging Face Hub repository containing:
  - `config.json` with `auto_map` (`trust_remote_code=True`)
  - Single or sharded `.safetensors` weights (+ `model.safetensors.index.json`)
  - `configuration_farai.py` and `modeling_farai.py`

Example:
    python scripts/export_hf.py \
        --model runs/tiny/final_model \
        --output-dir exported_hf/farai-tiny \
        --max-shard-size 4GB
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _cli_utils import ROOT  # noqa: F401
from farai import FaraiForCausalLM, load_lora_adapter
from farai import merge_lora
from farai.hf_compat import export_hf_remote_code


def main() -> None:
    p = argparse.ArgumentParser(description="Export Farai checkpoint to Hugging Face format.")
    p.add_argument("--model", type=Path, required=True, help="Saved Farai pretrained directory")
    p.add_argument("--output-dir", type=Path, required=True, help="Target HF export directory")
    p.add_argument("--lora-adapter", type=Path, default=None, help="Optional LoRA adapter to merge first")
    p.add_argument("--max-shard-size", type=str, default="5GB", help="e.g. '4GB', '500MB'")
    p.add_argument("--hf-tokenizer", type=str, default=None, help="Optional HF tokenizer repo/path to bundle")
    args = p.parse_args()

    model = FaraiForCausalLM.from_pretrained(args.model, device="cpu").eval()
    if args.lora_adapter is not None:
        load_lora_adapter(model, args.lora_adapter)
        merge_lora(model)

    hf_tok = None
    if args.hf_tokenizer is not None:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(args.hf_tokenizer)

    out_dir = export_hf_remote_code(
        model,
        args.output_dir,
        tokenizer=hf_tok,
        max_shard_size=args.max_shard_size,
    )
    print(f"Exported Hugging Face repository -> {out_dir}")


if __name__ == "__main__":
    main()
