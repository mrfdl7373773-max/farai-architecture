"""
Reasoning Budget Controller & Structured Output Parser (Gemini/Claude style).

Controls extended thinking during autoregressive or speculative generation:
  - Effort modes: `off` (blocks `<|think_start|>`), `low`, `medium`, `high`,
    or explicit `max_think_tokens` / `min_think_tokens`.
  - Graceful budget enforcement: when thinking tokens reach `max_think_tokens`,
    forces clean `<|think_end|>` closure so the model smoothly transitions into
    its final answer or tool call instead of getting cut off mid-thought.
  - Optional confidence-based early exit using `ReasoningHeads.confidence`.
  - Clean token-level structured parser splitting generated IDs into
    `thinking_ids`, `tool_call_spans`, and `answer_ids`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import Tensor

from ..config import FaraiSpecialTokens
from ..modules.reasoning import ReasoningEffort

DEFAULT_EFFORT_BUDGETS: Dict[ReasoningEffort, int] = {
    "off": 0,
    "low": 64,
    "medium": 256,
    "high": 1024,
}


@dataclass
class ParsedReasoningOutput:
    raw_ids: List[int]
    thinking_ids: List[int] = field(default_factory=list)
    tool_call_spans: List[List[int]] = field(default_factory=list)
    answer_ids: List[int] = field(default_factory=list)
    hit_think_budget: bool = False


class ThinkingBudgetController:
    """
    Stateful per-sequence logit processor managing extended thinking budgets.
    Works for batch size 1 or batched generation (tracks state per sample).
    """

    def __init__(
        self,
        special_tokens: FaraiSpecialTokens,
        effort: ReasoningEffort = "medium",
        max_think_tokens: Optional[int] = None,
        min_think_tokens: int = 0,
        early_stop_confidence: Optional[float] = None,
        batch_size: int = 1,
    ):
        self.sp = special_tokens
        self.effort = effort
        self.max_think_tokens = (
            DEFAULT_EFFORT_BUDGETS[effort]
            if max_think_tokens is None
            else max(0, int(max_think_tokens))
        )
        self.min_think_tokens = min(max(0, int(min_think_tokens)), self.max_think_tokens)
        self.early_stop_confidence = early_stop_confidence

        self.in_think: List[bool] = [False] * batch_size
        self.think_closed: List[bool] = [False] * batch_size
        self.think_counts: List[int] = [0] * batch_size
        self.hit_budget: List[bool] = [False] * batch_size

    def process_logits(
        self,
        logits: Tensor,
        confidence: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Modify next-token logits `(B, V)` to enforce thinking budget rules.
        """
        B = logits.shape[0]
        logits = logits.clone()
        for b in range(B):
            if self.max_think_tokens == 0:
                # Effort == "off": forbid entering think block
                logits[b, self.sp.think_start_id] = float("-inf")
                logits[b, self.sp.think_end_id] = float("-inf")
                continue

            if self.in_think[b]:
                # Check budget exhaustion or confidence early-stop
                conf_trigger = (
                    self.early_stop_confidence is not None
                    and confidence is not None
                    and self.think_counts[b] >= self.min_think_tokens
                    and float(confidence[b].item()) >= self.early_stop_confidence
                )
                if self.think_counts[b] >= self.max_think_tokens or conf_trigger:
                    if self.think_counts[b] >= self.max_think_tokens:
                        self.hit_budget[b] = True
                    # Force clean <|think_end|> closure
                    logits[b, :] = float("-inf")
                    logits[b, self.sp.think_end_id] = 0.0
                else:
                    # Do not allow premature EOS or nested <|think_start|> inside thinking
                    logits[b, self.sp.think_start_id] = float("-inf")
                    logits[b, self.sp.eos_id] = float("-inf")
                    if self.think_counts[b] < self.min_think_tokens:
                        logits[b, self.sp.think_end_id] = float("-inf")
            else:
                if self.think_closed[b]:
                    # Prevent reopening a second thinking block after closure
                    logits[b, self.sp.think_start_id] = float("-inf")
                logits[b, self.sp.think_end_id] = float("-inf")
        return logits

    def observe_tokens(self, token_ids: Tensor) -> None:
        """Update controller state after tokens `(B,)` are emitted."""
        for b in range(token_ids.shape[0]):
            tid = int(token_ids[b].item())
            if tid == self.sp.think_start_id:
                self.in_think[b] = True
            elif tid == self.sp.think_end_id:
                self.in_think[b] = False
                self.think_closed[b] = True
            elif self.in_think[b]:
                self.think_counts[b] += 1


def parse_structured_tokens(
    token_ids: List[int],
    special_tokens: FaraiSpecialTokens,
    hit_think_budget: bool = False,
) -> ParsedReasoningOutput:
    """
    Parse a generated token ID sequence into separated `thinking_ids`,
    `tool_call_spans`, and final `answer_ids`.
    """
    thinking: List[int] = []
    tool_calls: List[List[int]] = []
    answer: List[int] = []

    mode = "answer"
    cur_tool: List[int] = []

    for tid in token_ids:
        if tid == special_tokens.eos_id:
            break
        if tid == special_tokens.think_start_id:
            mode = "think"
            continue
        if tid == special_tokens.think_end_id:
            mode = "answer"
            continue
        if tid == special_tokens.tool_call_start_id:
            mode = "tool"
            cur_tool = []
            continue
        if tid == special_tokens.tool_call_end_id:
            if mode == "tool":
                tool_calls.append(cur_tool)
                cur_tool = []
            mode = "answer"
            continue

        if mode == "think":
            thinking.append(tid)
        elif mode == "tool":
            cur_tool.append(tid)
        else:
            answer.append(tid)

    if cur_tool:
        tool_calls.append(cur_tool)

    return ParsedReasoningOutput(
        raw_ids=list(token_ids),
        thinking_ids=thinking,
        tool_call_spans=tool_calls,
        answer_ids=answer,
        hit_think_budget=hit_think_budget,
    )
