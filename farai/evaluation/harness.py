"""
Built-in Lightweight Evaluation Harness & EleutherAI `lm-evaluation-harness`
Adapter for Farai (100% Tokenizer-Agnostic!).

Provides:
  1. `MultipleChoiceTask`: Exact raw & length-normalized log-likelihood scoring
     (MMLU / ARC / HellaSwag / PIQA / BoolQ style).
  2. `GenerativeReasoningTask`: End-to-end verifiable reasoning evaluation with
     `ThinkingBudgetController` or `SpeculativeDecoder`, structured `<|think|>`
     parsing, and pluggable verifier / exact-match / Pass@k scoring.
  3. `LongContextPPLTask`: Rolling sliding-window perplexity probe across long
     token streams to verify Hybrid 5:1 Attention + YaRN + Sinks.
  4. `FaraiEvalHarness`: Orchestrates suites and outputs JSON + Markdown tables.
  5. `FaraiLMEvalAdapter`: Direct drop-in model wrapper for EleutherAI's
     `lm_eval` (`loglikelihood`, `loglikelihood_rolling`, `generate_until`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..generation.speculative import SpeculativeDecoder, generate
from ..losses import gather_per_token_logprobs
from ..model import FaraiForCausalLM
from ..modules.reasoning import ReasoningEffort
from ..tokenizer import wrap_tokenizer
from ..training.distributed import unwrap_model


@dataclass
class EvalTaskResult:
    task_name: str
    task_type: str
    metrics: Dict[str, float]
    num_examples: int
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def score_continuation_loglikelihood(
    model: nn.Module,
    context_ids: Sequence[int],
    continuation_ids: Sequence[int],
    device: Optional[torch.device] = None,
) -> Tuple[float, bool]:
    """
    Compute exact `sum_t log P(continuation_t | context, continuation_{<t})`
    and whether the continuation is the exact greedy argmax at every position.
    """
    if not continuation_ids:
        return 0.0, True
    dev = device or next(model.parameters()).device
    ctx = list(context_ids)
    cont = list(continuation_ids)
    if not ctx:
        raw_m = unwrap_model(model)
        ctx = [raw_m.config.special_tokens.bos_id]

    full = torch.tensor([ctx + cont], dtype=torch.long, device=dev)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    out = model(inp, use_cache=False, return_logits=True)
    assert out.logits is not None

    L_cont = len(cont)
    cont_logits = out.logits[:, -L_cont:, :]
    cont_tgt = tgt[:, -L_cont:]
    lp = gather_per_token_logprobs(cont_logits, cont_tgt, softcap=None)
    is_greedy = bool((cont_logits.argmax(dim=-1) == cont_tgt).all().item())
    return float(lp.sum().item()), is_greedy


# ======================================================================
# 1. Multiple-Choice Log-Likelihood Task (ARC / HellaSwag / MMLU style)
# ======================================================================


@dataclass
class MultipleChoiceExample:
    context: Any  # str (when tokenizer given) OR List[int] token IDs
    choices: Sequence[Any]  # List[str] OR List[List[int]]
    label: int


class MultipleChoiceTask:
    """Evaluates raw accuracy & length-normalized accuracy (`acc_norm`) on MC tasks."""

    def __init__(
        self,
        name: str,
        examples: Sequence[MultipleChoiceExample],
        tokenizer: Optional[Any] = None,
    ):
        self.name = name
        self.examples = list(examples)
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None

    def _to_ids(self, item: Any) -> List[int]:
        if isinstance(item, str):
            if self.tokenizer is None:
                raise ValueError(f"Task {self.name!r} uses text examples; provide `tokenizer`.")
            return self.tokenizer.encode(item)
        return [int(x) for x in item]

    @torch.no_grad()
    def run(self, model: nn.Module) -> EvalTaskResult:
        model.eval()
        dev = next(model.parameters()).device
        t0 = time.perf_counter()

        correct_raw = 0
        correct_norm = 0
        for ex in self.examples:
            ctx_ids = self._to_ids(ex.context)
            raw_scores: List[float] = []
            norm_scores: List[float] = []
            for ch in ex.choices:
                ch_ids = self._to_ids(ch)
                ll, _ = score_continuation_loglikelihood(model, ctx_ids, ch_ids, device=dev)
                raw_scores.append(ll)
                norm_scores.append(ll / float(max(1, len(ch_ids))))
            pred_raw = int(max(range(len(raw_scores)), key=lambda i: raw_scores[i]))
            pred_norm = int(max(range(len(norm_scores)), key=lambda i: norm_scores[i]))
            if pred_raw == ex.label:
                correct_raw += 1
            if pred_norm == ex.label:
                correct_norm += 1

        n = max(1, len(self.examples))
        return EvalTaskResult(
            task_name=self.name,
            task_type="multiple_choice",
            metrics={
                "acc": correct_raw / float(n),
                "acc_norm": correct_norm / float(n),
            },
            num_examples=len(self.examples),
            elapsed_sec=time.perf_counter() - t0,
        )


# ======================================================================
# 2. Generative Reasoning Task (Verifiable / GSM8K / Code / Pass@k)
# ======================================================================


@dataclass
class GenerativeExample:
    prompt: Any  # str OR List[int]
    reference: Any  # target string, token list, or metadata passed to verifier


class GenerativeReasoningTask:
    """
    Generates answers (with optional `ThinkingBudgetController` and
    `SpeculativeDecoder`), parses `<|think|>` vs final answer, and scores with
    any pluggable verifier `verifier(predicted_answer, reference) -> bool/float`.
    """

    def __init__(
        self,
        name: str,
        examples: Sequence[GenerativeExample],
        verifier: Optional[Callable[[Any, Any], float]] = None,
        tokenizer: Optional[Any] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        num_samples: int = 1,
        reasoning_effort: Optional[ReasoningEffort] = None,
        max_think_tokens: Optional[int] = None,
        use_speculative: bool = False,
        draft_len: int = 4,
    ):
        self.name = name
        self.examples = list(examples)
        self.verifier = verifier
        self.tokenizer = wrap_tokenizer(tokenizer) if tokenizer is not None else None
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.num_samples = max(1, int(num_samples))
        self.reasoning_effort = reasoning_effort
        self.max_think_tokens = max_think_tokens
        self.use_speculative = use_speculative
        self.draft_len = int(draft_len)

    def _default_verify(self, pred: Any, ref: Any) -> float:
        if isinstance(pred, str) and isinstance(ref, str):
            return 1.0 if ref.strip() in pred.strip() else 0.0
        return 1.0 if pred == ref else 0.0

    @torch.no_grad()
    def run(self, model: nn.Module) -> EvalTaskResult:
        model.eval()
        raw_model: FaraiForCausalLM = unwrap_model(model)  # type: ignore[assignment]
        dev = next(raw_model.parameters()).device
        t0 = time.perf_counter()

        spec_dec = (
            SpeculativeDecoder(raw_model, draft_len=self.draft_len)
            if (self.use_speculative and raw_model.mtp_drafter is not None)
            else None
        )
        verify_fn = self.verifier or self._default_verify

        pass_count = 0
        total_score = 0.0
        total_think_toks = 0
        total_ans_toks = 0
        total_gens = 0

        for ex in self.examples:
            if isinstance(ex.prompt, str):
                if self.tokenizer is None:
                    raise ValueError(f"Task {self.name!r} uses text prompts; provide `tokenizer`.")
                p_ids = self.tokenizer.encode(ex.prompt)
            else:
                p_ids = [int(x) for x in ex.prompt]

            inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
            best_score = 0.0
            for _ in range(self.num_samples):
                if spec_dec is not None and self.max_think_tokens is None:
                    res = spec_dec.generate(
                        inp,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        reasoning_effort=self.reasoning_effort,
                    )
                else:
                    res = generate(
                        raw_model,
                        inp,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        reasoning_effort=self.reasoning_effort,
                        max_think_tokens=self.max_think_tokens,
                    )
                parsed = res.parsed[0]
                total_think_toks += len(parsed.thinking_ids)
                total_ans_toks += len(parsed.answer_ids)
                total_gens += 1

                pred_payload: Any = (
                    self.tokenizer.decode(parsed.answer_ids, skip_special_tokens=True)
                    if self.tokenizer is not None
                    else parsed.answer_ids
                )
                sc = float(verify_fn(pred_payload, ex.reference))
                best_score = max(best_score, sc)
                total_score += sc

            if best_score > 0.5:
                pass_count += 1

        n = max(1, len(self.examples))
        g = max(1, total_gens)
        return EvalTaskResult(
            task_name=self.name,
            task_type="generative_reasoning",
            metrics={
                f"pass@{self.num_samples}": pass_count / float(n),
                "mean_score": total_score / float(g),
                "mean_think_tokens": total_think_toks / float(g),
                "mean_answer_tokens": total_ans_toks / float(g),
            },
            num_examples=len(self.examples),
            elapsed_sec=time.perf_counter() - t0,
        )


# ======================================================================
# 3. Long-Context Rolling-Window Perplexity Task
# ======================================================================


class LongContextPPLTask:
    """Evaluates strided rolling-window perplexity over a long 1D token stream."""

    def __init__(
        self,
        name: str,
        token_stream: Sequence[int],
        window_size: int = 128,
        stride: int = 64,
    ):
        self.name = name
        self.tokens = [int(x) for x in token_stream]
        self.window_size = int(window_size)
        self.stride = max(1, int(stride))

    @torch.no_grad()
    def run(self, model: nn.Module) -> EvalTaskResult:
        model.eval()
        dev = next(model.parameters()).device
        t0 = time.perf_counter()

        seq = torch.tensor(self.tokens, dtype=torch.long, device=dev)
        L = seq.numel()
        nll_sum = 0.0
        scored = 0
        prev_end = 0

        for begin in range(0, max(1, L - 1), self.stride):
            end = min(begin + self.window_size + 1, L)
            if end - begin < 2:
                break
            chunk = seq[begin:end].unsqueeze(0)
            inp = chunk[:, :-1]
            tgt = chunk[:, 1:].clone()

            # Score only newly covered target tokens [prev_end .. end-1]
            keep_from = max(0, prev_end - begin)
            if keep_from > 0:
                tgt[:, :keep_from] = -100
            valid = int((tgt != -100).sum().item())
            if valid > 0:
                out = model(inp, targets=tgt, use_cache=False, return_logits=False)
                assert out.lm_loss is not None
                nll_sum += float(out.lm_loss.detach().float().item()) * valid
                scored += valid
            prev_end = end - 1
            if end == L:
                break

        mean_nll = nll_sum / float(max(1, scored))
        return EvalTaskResult(
            task_name=self.name,
            task_type="long_context_ppl",
            metrics={
                "nll": mean_nll,
                "perplexity": math.exp(min(mean_nll, 50.0)),
                "scored_tokens": float(scored),
            },
            num_examples=1,
            elapsed_sec=time.perf_counter() - t0,
        )


# ======================================================================
# 4. Harness Orchestrator + Markdown / JSON Reporter
# ======================================================================


class FaraiEvalHarness:
    """Runs multiple evaluation tasks and formats structured reports."""

    def __init__(self, tasks: Sequence[Any]):
        self.tasks = list(tasks)

    def run(self, model: nn.Module) -> List[EvalTaskResult]:
        return [task.run(model) for task in self.tasks]

    @staticmethod
    def format_markdown(results: Sequence[EvalTaskResult]) -> str:
        lines = [
            "| Task | Type | Examples | Metrics | Time (s) |",
            "|---|---|---:|---|---:|",
        ]
        for r in results:
            m_str = ", ".join(f"{k}={v:.4f}" for k, v in r.metrics.items())
            lines.append(
                f"| {r.task_name} | {r.task_type} | {r.num_examples} | {m_str} | {r.elapsed_sec:.2f} |"
            )
        return "\n".join(lines)


# ======================================================================
# 5. EleutherAI `lm-evaluation-harness` Direct Model Adapter
# ======================================================================


class FaraiLMEvalAdapter:
    """
    Drop-in adapter exposing EleutherAI `lm-evaluation-harness` methods:
      - `loglikelihood(requests)`
      - `loglikelihood_rolling(requests)`
      - `generate_until(requests)`

    Works with ANY user tokenizer (HF, tiktoken, SentencePiece, custom) and
    does NOT require `lm_eval` to be installed until actually used inside
    `lm_eval.simple_evaluate(...)`.
    """

    def __init__(
        self,
        model: FaraiForCausalLM,
        tokenizer: Any,
        max_length: int = 2048,
        device: Optional[torch.device] = None,
    ):
        self.model = unwrap_model(model)
        self.model.eval()
        self.tokenizer = wrap_tokenizer(tokenizer)
        self.max_length = int(max_length)
        self.device = device or next(self.model.parameters()).device

    @property
    def eot_token_id(self) -> int:
        return self.tokenizer.eos_id or self.model.config.special_tokens.eos_id

    @staticmethod
    def _unpack_args(req: Any) -> Tuple[Any, ...]:
        return req.args if hasattr(req, "args") else tuple(req)

    def loglikelihood(self, requests: Sequence[Any]) -> List[Tuple[float, bool]]:
        results: List[Tuple[float, bool]] = []
        for req in requests:
            context, continuation = self._unpack_args(req)
            ctx_ids = self.tokenizer.encode(str(context))
            cont_ids = self.tokenizer.encode(str(continuation))
            if len(ctx_ids) + len(cont_ids) > self.max_length:
                keep_ctx = max(1, self.max_length - len(cont_ids))
                ctx_ids = ctx_ids[-keep_ctx:]
            results.append(
                score_continuation_loglikelihood(self.model, ctx_ids, cont_ids, device=self.device)
            )
        return results

    def loglikelihood_rolling(self, requests: Sequence[Any]) -> List[float]:
        results: List[float] = []
        for req in requests:
            (text,) = self._unpack_args(req)
            ids = self.tokenizer.encode(str(text))
            if len(ids) < 2:
                results.append(0.0)
                continue
            task = LongContextPPLTask("rolling", ids, window_size=self.max_length - 1, stride=max(1, self.max_length // 2))
            res = task.run(self.model)
            results.append(-res.metrics["nll"] * res.metrics["scored_tokens"])
        return results

    def generate_until(self, requests: Sequence[Any]) -> List[str]:
        outputs: List[str] = []
        for req in requests:
            context, gen_kwargs = self._unpack_args(req)
            gen_kwargs = dict(gen_kwargs or {})
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", 64))
            temp = float(gen_kwargs.get("temperature", 0.0))

            ctx_ids = self.tokenizer.encode(str(context))[-self.max_length :]
            inp = torch.tensor([ctx_ids], dtype=torch.long, device=self.device)
            res = generate(
                self.model,  # type: ignore[arg-type]
                inp,
                max_new_tokens=max_gen,
                temperature=temp,
            )
            text = self.tokenizer.decode(res.generated_ids[0].tolist(), skip_special_tokens=True)
            for stop_str in until:
                if stop_str and stop_str in text:
                    text = text.split(stop_str, 1)[0]
            outputs.append(text)
        return outputs
