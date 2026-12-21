"""Shared CLI helpers for Farai scripts (strictly tokenizer-agnostic)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from farai.tokenizer import (
    ByteLevelFallbackTokenizer,
    TokenizerAdapter,
    wrap_tokenizer,
)


def load_cli_tokenizer(spec: Optional[str]) -> Optional[TokenizerAdapter]:
    """
    Load ANY user-chosen tokenizer from a CLI specification string:
      - `None` / `"none"`: no tokenizer (pure token-ID mode)
      - `"byte"` / `"fallback"`: zero-dependency `ByteLevelFallbackTokenizer`
      - `"tiktoken:<encoding>"`: e.g. `tiktoken:cl100k_base` or `tiktoken:o200k_base`
      - `"spm:<path.model>"`: SentencePiece `.model` file
      - `"hf:<repo_or_path>"` or `<repo_or_path>`: Hugging Face `AutoTokenizer`
    """
    if spec is None or spec.strip().lower() in ("", "none"):
        return None
    s = spec.strip()
    low = s.lower()

    if low in ("byte", "fallback", "byte_fallback"):
        return wrap_tokenizer(ByteLevelFallbackTokenizer())

    if low.startswith("tiktoken:"):
        import tiktoken

        enc_name = s.split(":", 1)[1]
        return wrap_tokenizer(tiktoken.get_encoding(enc_name))

    if low.startswith("spm:") or low.startswith("sentencepiece:"):
        import sentencepiece as spm

        model_path = s.split(":", 1)[1]
        proc = spm.SentencePieceProcessor(model_file=model_path)
        return wrap_tokenizer(proc)

    repo_or_path = s.split(":", 1)[1] if low.startswith("hf:") else s
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_or_path)
    return wrap_tokenizer(tok)
