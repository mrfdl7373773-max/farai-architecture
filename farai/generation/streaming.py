"""
Real-Time Token & Text Streaming Engine for Farai (100% Tokenizer-Agnostic).

Features:
  - `generate_stream(...)`: yields `StreamEvent` per generated token with live
    structured phase tracking (`"thinking" | "answer" | "tool" | "done"`),
    confidence score, and instantaneous tokens/sec throughput.
  - Incremental UTF-8-safe text delta decoding when ANY user tokenizer is
    provided (Hugging Face, tiktoken, SentencePiece, or custom) — or pure
    token-ID streaming when `tokenizer=None`.
  - `FaraiEngine`: ergonomic high-level chat & text inference wrapper.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Union

import torch
from torch import Tensor

from ..model import FaraiForCausalLM
from ..modules.cache import HybridKVCache, StaticHybridKVCache
from ..modules.multimodal import AudioInput, ImageInput, VideoInput
from ..modules.reasoning import ReasoningEffort
from ..tokenizer import TokenizerAdapter, format_sft_conversation, wrap_tokenizer
from .budget import ThinkingBudgetController
from .speculative import (
    GenerationResult,
    SpeculativeDecoder,
    _apply_repetition_penalty,
    _sample_from_logits,
    generate,
)

StreamPhase = Literal["thinking", "answer", "tool", "done"]


@dataclass
class StreamEvent:
    token_id: int
    text_delta: str
    phase: StreamPhase
    step: int
    is_finished: bool = False
    confidence: Optional[float] = None
    tokens_per_sec: float = 0.0


@torch.no_grad()
def generate_stream(
    model: FaraiForCausalLM,
    input_ids: Tensor,
    max_new_tokens: int = 128,
    tokenizer: Optional[Any] = None,
    attention_mask: Optional[Tensor] = None,
    images: ImageInput = None,
    videos: VideoInput = None,
    audio: AudioInput = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    reasoning_effort: Optional[ReasoningEffort] = None,
    max_think_tokens: Optional[int] = None,
    min_think_tokens: int = 0,
    early_stop_confidence: Optional[float] = None,
    stop_on_eos: bool = True,
    stop_token_ids: Optional[Sequence[int]] = None,
    use_static_cache: bool = False,
) -> Iterator[StreamEvent]:
    """
    Stream generated tokens one-by-one for batch_size=1 with real-time
    reasoning phase detection (`thinking` / `answer` / `tool` / `done`)
    and optional tokenizer-agnostic incremental text decoding.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("generate_stream expects batch_size == 1.")

    model.eval()
    device = input_ids.device
    sp = model.config.special_tokens
    adapter: Optional[TokenizerAdapter] = (
        wrap_tokenizer(tokenizer) if tokenizer is not None else None
    )

    stop_ids = set(int(x) for x in (stop_token_ids or ()))
    if stop_on_eos:
        stop_ids.add(sp.eos_id)

    controller: Optional[ThinkingBudgetController] = None
    if reasoning_effort is not None or max_think_tokens is not None:
        controller = ThinkingBudgetController(
            special_tokens=sp,
            effort=reasoning_effort or "medium",
            max_think_tokens=max_think_tokens,
            min_think_tokens=min_think_tokens,
            early_stop_confidence=early_stop_confidence,
            batch_size=1,
        )

    need_reasoning = model.reasoning_heads is not None and (
        early_stop_confidence is not None or reasoning_effort is not None
    )

    kv_cache: Union[HybridKVCache, StaticHybridKVCache]
    if use_static_cache and images is None and videos is None and audio is None:
        kv_cache = StaticHybridKVCache(
            model.config,
            batch_size=1,
            max_cache_len=input_ids.shape[1] + max_new_tokens + 2,
            device=device,
            dtype=next(model.parameters()).dtype,
        )
    else:
        kv_cache = HybridKVCache(model.config)

    t0 = time.perf_counter()
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        kv_cache=kv_cache,
        use_cache=True,
        images=images,
        videos=videos,
        audio=audio,
        reasoning_effort=reasoning_effort,
        return_logits=True,
        return_reasoning_heads=need_reasoning,
    )
    assert out.logits is not None

    next_logits = out.logits[:, -1, :]
    step_conf = out.reasoning.confidence[:, -1] if out.reasoning is not None else None
    history_ids = input_ids
    emitted_ids: List[int] = []
    prev_decoded = ""
    phase: StreamPhase = "answer"

    for step in range(max_new_tokens):
        if repetition_penalty != 1.0:
            next_logits = _apply_repetition_penalty(next_logits, history_ids, repetition_penalty)
        if controller is not None:
            next_logits = controller.process_logits(next_logits, confidence=step_conf)

        next_tok, _ = _sample_from_logits(
            next_logits, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p
        )
        tid = int(next_tok.item())
        emitted_ids.append(tid)
        if repetition_penalty != 1.0:
            history_ids = torch.cat([history_ids, next_tok.unsqueeze(1)], dim=1)
        if controller is not None:
            controller.observe_tokens(next_tok)

        # Update structured reasoning phase
        if tid == sp.think_start_id:
            phase = "thinking"
        elif tid == sp.think_end_id:
            phase = "answer"
        elif tid == sp.tool_call_start_id:
            phase = "tool"
        elif tid == sp.tool_call_end_id:
            phase = "answer"

        # Incremental UTF-8-safe text delta (re-decodes full buffer and slices delta!)
        delta = ""
        if adapter is not None:
            full_text = adapter.decode(emitted_ids, skip_special_tokens=True)
            if full_text.startswith(prev_decoded):
                delta = full_text[len(prev_decoded) :]
            else:
                delta = full_text
            prev_decoded = full_text

        is_stop = tid in stop_ids or (step + 1 >= max_new_tokens)
        elapsed = max(1e-6, time.perf_counter() - t0)
        yield StreamEvent(
            token_id=tid,
            text_delta=delta,
            phase=("done" if tid in stop_ids else phase),
            step=step + 1,
            is_finished=is_stop,
            confidence=(float(step_conf[0].item()) if step_conf is not None else None),
            tokens_per_sec=(step + 1) / elapsed,
        )

        if tid in stop_ids:
            break

        if step + 1 < max_new_tokens:
            out = model(
                input_ids=next_tok.unsqueeze(1),
                kv_cache=kv_cache,
                use_cache=True,
                reasoning_effort=reasoning_effort,
                return_logits=True,
                return_reasoning_heads=need_reasoning,
            )
            assert out.logits is not None
            next_logits = out.logits[:, -1, :]
            step_conf = out.reasoning.confidence[:, -1] if out.reasoning is not None else None


class FaraiEngine:
    """
    Production-ready, tokenizer-agnostic inference engine wrapping
    `FaraiForCausalLM` with standard, speculative, and streaming generation.
    """

    def __init__(
        self,
        model: FaraiForCausalLM,
        tokenizer: Any,
        device: Optional[torch.device] = None,
        use_speculative: bool = False,
        draft_len: int = 4,
    ):
        self.model = model
        self.model.eval()
        self.tokenizer = wrap_tokenizer(tokenizer)
        self.device = device or next(model.parameters()).device
        self.speculative = (
            SpeculativeDecoder(model, draft_len=draft_len)
            if (use_speculative and model.mtp_drafter is not None)
            else None
        )

    def _encode_prompt(self, prompt: str) -> Tensor:
        ids = self.tokenizer.encode(prompt)
        if not ids:
            ids = [self.model.config.special_tokens.bos_id]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        reasoning_effort: Optional[ReasoningEffort] = None,
        max_think_tokens: Optional[int] = None,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
    ) -> Dict[str, Any]:
        inp = self._encode_prompt(prompt)
        if (
            self.speculative is not None
            and max_think_tokens is None
            and top_k == 0
            and top_p == 1.0
            and min_p == 0.0
            and repetition_penalty == 1.0
        ):
            res = self.speculative.generate(
                inp,
                max_new_tokens=max_new_tokens,
                images=images,
                videos=videos,
                audio=audio,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
        else:
            res = generate(
                self.model,
                inp,
                max_new_tokens=max_new_tokens,
                images=images,
                videos=videos,
                audio=audio,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                reasoning_effort=reasoning_effort,
                max_think_tokens=max_think_tokens,
            )

        parsed = res.parsed[0]
        return {
            "text": self.tokenizer.decode(res.generated_ids[0].tolist(), skip_special_tokens=True),
            "thinking": self.tokenizer.decode(parsed.thinking_ids, skip_special_tokens=True),
            "answer": self.tokenizer.decode(parsed.answer_ids, skip_special_tokens=True),
            "result": res,
        }

    def stream_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        **kwargs: Any,
    ) -> Iterator[StreamEvent]:
        inp = self._encode_prompt(prompt)
        return generate_stream(
            self.model,
            inp,
            max_new_tokens=max_new_tokens,
            tokenizer=self.tokenizer,
            **kwargs,
        )

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        max_new_tokens: int = 128,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        formatted = format_sft_conversation(
            messages,
            self.tokenizer,
            self.model.config.special_tokens,
            add_eos=False,
        )
        inp = torch.tensor([formatted.input_ids], dtype=torch.long, device=self.device)
        res = generate(self.model, inp, max_new_tokens=max_new_tokens, **kwargs)
        parsed = res.parsed[0]
        return {
            "text": self.tokenizer.decode(res.generated_ids[0].tolist(), skip_special_tokens=True),
            "thinking": self.tokenizer.decode(parsed.thinking_ids, skip_special_tokens=True),
            "answer": self.tokenizer.decode(parsed.answer_ids, skip_special_tokens=True),
            "result": res,
        }
