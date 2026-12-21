"""
Tokenizer-Agnostic Interface & Adapters for Farai.

Farai deliberately NEVER locks users into a single tokenizer. You can pair
`FaraiForCausalLM` with:
  - Any Hugging Face `AutoTokenizer` / `PreTrainedTokenizerBase`
  - Rust `tokenizers.Tokenizer`
  - OpenAI `tiktoken.Encoding`
  - Google `sentencepiece.SentencePieceProcessor`
  - Any custom Python object implementing `.encode(text) -> List[int]` and
    `.decode(ids) -> str`
  - Or NO tokenizer at all when training on pre-tokenized `.bin` / `.jsonl` / `.parquet` data!

`ByteLevelFallbackTokenizer` is provided strictly as an optional zero-dependency
convenience for quick offline tests and CI smoke runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from .config import FaraiConfig, FaraiSpecialTokens


@runtime_checkable
class FaraiTokenizerProtocol(Protocol):
    """Minimal duck-typed protocol satisfied by virtually any tokenizer."""

    def encode(self, text: str) -> List[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class TokenizerAdapter:
    """
    Universal zero-lock-in wrapper normalizing Hugging Face, Rust `tokenizers`,
    `tiktoken`, `sentencepiece`, or custom callables into one consistent API.
    """

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: Optional[int] = None,
        pad_id: Optional[int] = None,
        bos_id: Optional[int] = None,
        eos_id: Optional[int] = None,
        encode_fn: Optional[Callable[[str], List[int]]] = None,
        decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    ):
        self.raw = tokenizer
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self._vocab_size_override = vocab_size
        self._pad_id_override = pad_id
        self._bos_id_override = bos_id
        self._eos_id_override = eos_id

    @classmethod
    def from_callables(
        cls,
        encode_fn: Callable[[str], List[int]],
        decode_fn: Callable[[Sequence[int]], str],
        vocab_size: int,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> "TokenizerAdapter":
        return cls(
            tokenizer=None,
            vocab_size=vocab_size,
            pad_id=pad_id,
            bos_id=bos_id,
            eos_id=eos_id,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
        )

    @property
    def vocab_size(self) -> int:
        if self._vocab_size_override is not None:
            return int(self._vocab_size_override)
        tok = self.raw
        # HF PreTrainedTokenizer: len(tok) includes added special tokens
        if hasattr(tok, "__len__"):
            try:
                n = len(tok)
                if isinstance(n, int) and n > 0:
                    return n
            except TypeError:
                pass
        for attr in ("n_vocab", "vocab_size"):
            val = getattr(tok, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        for meth in ("get_vocab_size", "get_piece_size"):
            fn = getattr(tok, meth, None)
            if callable(fn):
                return int(fn())
        raise ValueError(
            "Could not infer `vocab_size` from tokenizer; pass `vocab_size=...` to TokenizerAdapter."
        )

    def _resolve_id(self, override: Optional[int], attrs: Tuple[str, ...], methods: Tuple[str, ...]) -> Optional[int]:
        if override is not None:
            return int(override)
        tok = self.raw
        for a in attrs:
            v = getattr(tok, a, None)
            if isinstance(v, int) and v >= 0:
                return v
        for m in methods:
            fn = getattr(tok, m, None)
            if callable(fn):
                try:
                    v = fn()
                    if isinstance(v, int) and v >= 0:
                        return v
                except TypeError:
                    pass
        return None

    @property
    def pad_id(self) -> Optional[int]:
        return self._resolve_id(self._pad_id_override, ("pad_token_id", "pad_id"), ("pad_id",))

    @property
    def bos_id(self) -> Optional[int]:
        return self._resolve_id(self._bos_id_override, ("bos_token_id", "bos_id"), ("bos_id",))

    @property
    def eos_id(self) -> Optional[int]:
        return self._resolve_id(self._eos_id_override, ("eos_token_id", "eos_id", "eot_token"), ("eos_id",))

    def token_to_id(self, token: str) -> Optional[int]:
        tok = self.raw
        if tok is None:
            return None
        # Rust tokenizers / custom
        fn = getattr(tok, "token_to_id", None)
        if callable(fn):
            tid = fn(token)
            return int(tid) if isinstance(tid, int) and tid >= 0 else None
        # Hugging Face PreTrainedTokenizer
        fn = getattr(tok, "convert_tokens_to_ids", None)
        if callable(fn):
            tid = fn(token)
            unk = getattr(tok, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk or token == getattr(tok, "unk_token", None)):
                # Verify token actually exists in vocab/added_tokens
                vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else None
                if vocab is None or token in vocab:
                    return int(tid)
        # SentencePiece
        fn = getattr(tok, "piece_to_id", None)
        if callable(fn):
            tid = fn(token)
            unk = tok.unk_id() if hasattr(tok, "unk_id") else -1
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return int(tid)
        # tiktoken
        special = getattr(tok, "_special_tokens", None)
        if isinstance(special, dict) and token in special:
            return int(special[token])
        return None

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        if self._encode_fn is not None:
            ids = list(self._encode_fn(text))
        else:
            tok = self.raw
            if hasattr(tok, "encode_as_ids"):
                # SentencePiece
                ids = list(tok.encode_as_ids(text))
            elif hasattr(tok, "encode"):
                # Handle HF (`add_special_tokens=False`), tiktoken (`allowed_special="all"`),
                # Rust `tokenizers` (returns `Encoding` with `.ids`), or plain `.encode(str)`
                try:
                    res = tok.encode(text, add_special_tokens=False)
                except TypeError:
                    try:
                        res = tok.encode(text, allowed_special="all")
                    except TypeError:
                        res = tok.encode(text)
                if hasattr(res, "ids"):
                    ids = list(res.ids)
                else:
                    ids = [int(x) for x in res]
            else:
                raise TypeError(f"Unsupported tokenizer object: {type(tok)!r}")

        if add_bos and self.bos_id is not None and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None and (not ids or ids[-1] != self.eos_id):
            ids = ids + [self.eos_id]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> str:
        id_list = [int(x) for x in token_ids]
        if self._decode_fn is not None:
            return str(self._decode_fn(id_list))
        tok = self.raw
        if hasattr(tok, "decode_ids"):
            return str(tok.decode_ids(id_list))
        if hasattr(tok, "decode"):
            try:
                return str(tok.decode(id_list, skip_special_tokens=skip_special_tokens))
            except TypeError:
                return str(tok.decode(id_list))
        raise TypeError(f"Unsupported tokenizer object for decode: {type(tok)!r}")


def wrap_tokenizer(tokenizer: Any) -> TokenizerAdapter:
    """Return `tokenizer` as a `TokenizerAdapter` (no-op if already wrapped)."""
    if isinstance(tokenizer, TokenizerAdapter):
        return tokenizer
    return TokenizerAdapter(tokenizer)


def bind_special_tokens(
    tokenizer: Any,
    config: FaraiConfig,
    register_missing: bool = True,
    model: Optional[Any] = None,
    pad_to_multiple_of: Optional[int] = 64,
) -> Tuple[TokenizerAdapter, FaraiSpecialTokens]:
    """
    Bind ANY user-provided tokenizer to `FaraiConfig` (and optionally resize `model`).

    Behavior:
      1. Preserves the user's native `pad_id`, `bos_id`, `eos_id` whenever present.
      2. If `register_missing=True` and the tokenizer supports adding special tokens
         (e.g. HF `AutoTokenizer` or Rust `tokenizers`), registers any missing
         Farai control tokens (`<|think_start|>`, `<|image_pad|>`, etc.).
      3. For immutable tokenizers (e.g. `tiktoken`), allocates non-colliding
         control IDs cleanly above the tokenizer's native vocab range and grows
         `config.vocab_size` accordingly.
      4. Updates `config.vocab_size` and `config.special_tokens`, and if `model`
         is passed, resizes model embeddings & MTP heads automatically.
    """
    adapter = wrap_tokenizer(tokenizer)
    raw = adapter.raw
    canon = FaraiSpecialTokens.token_strings()

    # Optional registration on mutable tokenizers (HF / Rust tokenizers)
    if register_missing and raw is not None:
        missing_tokens = [
            tok_str
            for field_name, tok_str in canon.items()
            if field_name not in ("pad_id", "bos_id", "eos_id")
            and adapter.token_to_id(tok_str) is None
        ]
        if missing_tokens:
            if hasattr(raw, "add_special_tokens"):
                try:
                    raw.add_special_tokens({"additional_special_tokens": missing_tokens})
                except Exception:
                    pass
            elif hasattr(raw, "add_tokens"):
                try:
                    raw.add_tokens(missing_tokens)
                except Exception:
                    pass

    base_vocab = adapter.vocab_size
    sp_dict: Dict[str, int] = {}
    used_ids: set[int] = set()

    # Resolve native pad / bos / eos first
    eos_id = adapter.eos_id
    bos_id = adapter.bos_id
    pad_id = adapter.pad_id

    next_extra_id = base_vocab
    if eos_id is None:
        eos_id = adapter.token_to_id(canon["eos_id"])
    if eos_id is None:
        eos_id = next_extra_id
        next_extra_id += 1
    sp_dict["eos_id"] = eos_id
    used_ids.add(eos_id)

    if bos_id is None:
        bos_id = adapter.token_to_id(canon["bos_id"])
    if bos_id is None:
        bos_id = eos_id
    sp_dict["bos_id"] = bos_id
    used_ids.add(bos_id)

    if pad_id is None:
        pad_id = adapter.token_to_id(canon["pad_id"])
    if pad_id is None:
        pad_id = eos_id
    sp_dict["pad_id"] = pad_id
    used_ids.add(pad_id)

    # Resolve or allocate all remaining Farai structured control tokens
    for field_name, tok_str in canon.items():
        if field_name in ("pad_id", "bos_id", "eos_id"):
            continue
        tid = adapter.token_to_id(tok_str)
        if tid is None:
            while next_extra_id in used_ids:
                next_extra_id += 1
            tid = next_extra_id
            next_extra_id += 1
        sp_dict[field_name] = int(tid)
        used_ids.add(int(tid))

    required_vocab = max(base_vocab, next_extra_id, max(sp_dict.values()) + 1)
    if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
        rem = required_vocab % pad_to_multiple_of
        if rem != 0:
            required_vocab += pad_to_multiple_of - rem

    new_sp = FaraiSpecialTokens.from_dict(sp_dict)
    config.special_tokens = new_sp
    config.vocab_size = max(32, required_vocab)

    if model is not None and hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(config.vocab_size)

    return adapter, new_sp


@dataclass
class FormattedSFTExample:
    input_ids: List[int]
    targets: List[int]


def format_sft_conversation(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any,
    special_tokens: FaraiSpecialTokens,
    add_bos: bool = True,
    add_eos: bool = True,
    ignore_index: int = -100,
) -> FormattedSFTExample:
    """
    Tokenizer-agnostic SFT conversation formatter that supports optional
    `thinking` and `tool_calls` fields on assistant turns and masks all
    non-assistant tokens to `ignore_index` (-100).

    Each message dict supports:
      - `role`: "system" | "user" | "assistant" | "tool"
      - `content`: text string
      - optional `thinking`: reasoning chain wrapped in `<|think_start|>...<|think_end|>`
      - optional `tool_call`: tool call text wrapped in `<|tool_call_start|>...<|tool_call_end|>`
    """
    adapter = wrap_tokenizer(tokenizer)
    tokens: List[int] = []
    loss_mask: List[bool] = []  # True where target should be supervised

    if add_bos:
        tokens.append(special_tokens.bos_id)
        loss_mask.append(False)

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        thinking = msg.get("thinking")
        tool_call = msg.get("tool_call")

        header_ids = adapter.encode(f"{role}:\n")
        tokens.extend(header_ids)
        loss_mask.extend([False] * len(header_ids))

        is_assistant = role == "assistant"
        if is_assistant and thinking:
            t_ids = [special_tokens.think_start_id] + adapter.encode(str(thinking)) + [special_tokens.think_end_id]
            tokens.extend(t_ids)
            loss_mask.extend([True] * len(t_ids))

        if is_assistant and tool_call:
            tc_ids = [special_tokens.tool_call_start_id] + adapter.encode(str(tool_call)) + [special_tokens.tool_call_end_id]
            tokens.extend(tc_ids)
            loss_mask.extend([True] * len(tc_ids))

        if role == "tool":
            tr_ids = [special_tokens.tool_result_start_id] + adapter.encode(content) + [special_tokens.tool_result_end_id]
            tokens.extend(tr_ids)
            loss_mask.extend([False] * len(tr_ids))
        else:
            body_ids = adapter.encode(content)
            tokens.extend(body_ids)
            loss_mask.extend([is_assistant] * len(body_ids))

        sep_ids = adapter.encode("\n")
        tokens.extend(sep_ids)
        loss_mask.extend([is_assistant] * len(sep_ids))

    if add_eos:
        tokens.append(special_tokens.eos_id)
        # Supervise EOS if the final turn was assistant
        supervise_eos = bool(messages and str(messages[-1].get("role", "")).lower() == "assistant")
        loss_mask.append(supervise_eos)

    if len(tokens) < 2:
        return FormattedSFTExample(input_ids=tokens, targets=[ignore_index] * len(tokens))

    # Next-token shift: input_ids[t] predicts targets[t] = tokens[t+1]
    input_ids = tokens[:-1]
    targets = [
        tokens[i + 1] if loss_mask[i + 1] else ignore_index
        for i in range(len(tokens) - 1)
    ]
    return FormattedSFTExample(input_ids=input_ids, targets=targets)


class ByteLevelFallbackTokenizer:
    """
    Optional, zero-dependency UTF-8 byte-level tokenizer with Farai special tokens.
    Provided strictly for offline smoke tests / examples — users should plug in
    their own tokenizer of choice (HF, tiktoken, SentencePiece, custom BPE, etc.).
    """

    def __init__(self, vocab_size: int = 4096):
        if vocab_size < 320:
            raise ValueError(f"ByteLevelFallbackTokenizer requires vocab_size >= 320, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.special_tokens = FaraiSpecialTokens.for_vocab(self.vocab_size)
        self.pad_token_id = self.special_tokens.pad_id
        self.bos_token_id = self.special_tokens.bos_id
        self.eos_token_id = self.special_tokens.eos_id
        self._byte_offset = 16  # bytes 0..255 map to IDs 16..271

        canon = FaraiSpecialTokens.token_strings()
        self._str_to_id: Dict[str, int] = {
            tok_str: getattr(self.special_tokens, field_name)
            for field_name, tok_str in canon.items()
        }
        self._id_to_str: Dict[int, str] = {v: k for k, v in self._str_to_id.items()}

    def __len__(self) -> int:
        return self.vocab_size

    def token_to_id(self, token: str) -> Optional[int]:
        return self._str_to_id.get(token)

    def encode(self, text: str) -> List[int]:
        # Recognize embedded Farai special token strings cleanly
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            if text[i] == "<" and text[i : i + 2] == "<|":
                end = text.find("|>", i + 2)
                if end != -1:
                    cand = text[i : end + 2]
                    if cand in self._str_to_id:
                        ids.append(self._str_to_id[cand])
                        i = end + 2
                        matched = True
            if not matched:
                # Encode until next potential special token
                nxt = text.find("<|", i + 1)
                chunk = text[i:] if nxt == -1 else text[i:nxt]
                for b in chunk.encode("utf-8"):
                    ids.append(self._byte_offset + b)
                i = n if nxt == -1 else nxt
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def _flush() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            t = int(tid)
            if t in self._id_to_str:
                _flush()
                if not skip_special_tokens:
                    out_parts.append(self._id_to_str[t])
            elif self._byte_offset <= t < self._byte_offset + 256:
                byte_buf.append(t - self._byte_offset)
        _flush()
        return "".join(out_parts)
