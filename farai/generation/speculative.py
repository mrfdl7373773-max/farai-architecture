"""
Complete Autoregressive & Mathematically Exact Speculative Decoding Engine
for Farai.

Features:
  1. Standard autoregressive `generate()` with top-k / top-p / min-p /
     temperature / repetition_penalty / custom stop_token_ids, multimodal
     prefill, bounded `HybridKVCache` OR fixed-shape `StaticHybridKVCache`
     (CUDA Graph / `torch.compile` friendly), and `ThinkingBudgetController`.
  2. Exact `SpeculativeDecoder` powered by `MultiStepMTPDrafter`:
     - Greedy mode: provably bit-for-bit identical to autoregressive greedy!
     - Stochastic mode (Leviathan et al. 2023): exact lossless rejection
       sampling `accept if u < min(1, p_target(x) / p_draft(x))` with residual
       distribution `normalize(max(0, p_target - p_draft))` on rejection!
     - Lossless `HybridKVCache.crop()` rollback on both global and local
       sliding-window layers (protected by `local_cache_spec_slack`).
     - Live telemetry: tokens accepted, draft steps, mean acceptance length,
       and main-model forward passes saved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from ..model import FaraiForCausalLM
from ..modules.cache import HybridKVCache, StaticHybridKVCache
from ..modules.multimodal import AudioInput, ImageInput, VideoInput
from ..modules.reasoning import ReasoningEffort
from .budget import ParsedReasoningOutput, ThinkingBudgetController, parse_structured_tokens


def _apply_repetition_penalty(
    logits: Tensor,
    seen_ids: Tensor,
    penalty: float,
) -> Tensor:
    """Keskar et al. (2019) repetition penalty over previously generated token IDs."""
    if penalty == 1.0 or seen_ids.numel() == 0:
        return logits
    out = logits.clone()
    B = out.shape[0]
    for b in range(B):
        uniq = torch.unique(seen_ids[b])
        scores = out[b, uniq]
        out[b, uniq] = torch.where(scores < 0, scores * penalty, scores / penalty)
    return out


def _sample_from_logits(
    logits: Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> Tuple[Tensor, Tensor]:
    """
    Sample token IDs `(B,)` and return `(token_ids, probs (B, V))`.
    Supports greedy (`temperature <= 0`), top-k, top-p (nucleus), and min-p.
    """
    if temperature <= 0.0:
        tok = logits.argmax(dim=-1)
        probs = F.softmax(logits.float(), dim=-1)
        return tok, probs

    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))

    if min_p > 0.0:
        base_probs = F.softmax(scaled, dim=-1)
        thresh = base_probs.max(dim=-1, keepdim=True).values * float(min_p)
        below = base_probs < thresh
        # Always preserve at least the top-1 token
        top1_idx = base_probs.argmax(dim=-1, keepdim=True)
        below.scatter_(1, top1_idx, False)
        scaled = scaled.masked_fill(below, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        scatter_mask = torch.zeros_like(remove).scatter(1, sorted_idx, remove)
        scaled = scaled.masked_fill(scatter_mask, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return tok, probs


@dataclass
class GenerationResult:
    generated_ids: Tensor  # (B, L_gen)
    full_ids: Tensor  # (B, T_prompt + L_gen)
    parsed: List[ParsedReasoningOutput] = field(default_factory=list)
    mean_confidence: Optional[float] = None
    # Speculative decoding telemetry (populated by SpeculativeDecoder)
    main_forward_calls: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / float(self.draft_tokens_proposed)

    @property
    def tokens_per_main_step(self) -> float:
        if self.main_forward_calls == 0:
            return 0.0
        return float(self.generated_ids.shape[1]) / float(self.main_forward_calls)


@torch.no_grad()
def generate(
    model: FaraiForCausalLM,
    input_ids: Tensor,
    max_new_tokens: int = 64,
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
) -> GenerationResult:
    """
    Standard autoregressive generation with HybridKVCache (or StaticHybridKVCache
    for fixed-shape CUDA Graph / `torch.compile` decode), multimodal prefill,
    and optional ThinkingBudgetController.
    """
    model.eval()
    B = input_ids.shape[0]
    device = input_ids.device
    sp = model.config.special_tokens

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
            batch_size=B,
        )

    need_reasoning = early_stop_confidence is not None and model.reasoning_heads is not None

    kv_cache: Union[HybridKVCache, StaticHybridKVCache]
    if use_static_cache and images is None and videos is None and audio is None:
        dtype = next(model.parameters()).dtype
        kv_cache = StaticHybridKVCache(
            model.config,
            batch_size=B,
            max_cache_len=input_ids.shape[1] + max_new_tokens + 2,
            device=device,
            dtype=dtype,
        )
    else:
        kv_cache = HybridKVCache(model.config)

    # 1. Prefill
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

    generated: List[Tensor] = []
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    conf_records: List[float] = []
    main_calls = 1
    history_ids = input_ids

    next_logits = out.logits[:, -1, :]
    step_conf = out.reasoning.confidence[:, -1] if out.reasoning is not None else None
    if step_conf is not None:
        conf_records.append(float(step_conf.mean().item()))

    for step in range(max_new_tokens):
        if repetition_penalty != 1.0:
            next_logits = _apply_repetition_penalty(next_logits, history_ids, repetition_penalty)
        if controller is not None:
            next_logits = controller.process_logits(next_logits, confidence=step_conf)

        next_tok, _ = _sample_from_logits(
            next_logits, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p
        )
        next_tok = torch.where(finished, torch.full_like(next_tok, sp.eos_id), next_tok)
        generated.append(next_tok)
        if repetition_penalty != 1.0:
            history_ids = torch.cat([history_ids, next_tok.unsqueeze(1)], dim=1)

        if controller is not None:
            controller.observe_tokens(next_tok)

        if stop_ids:
            hit = torch.zeros(B, dtype=torch.bool, device=device)
            for sid in stop_ids:
                hit = hit | (next_tok == sid)
            finished = finished | hit
            if bool(finished.all().item()):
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
            main_calls += 1
            next_logits = out.logits[:, -1, :]
            step_conf = out.reasoning.confidence[:, -1] if out.reasoning is not None else None
            if step_conf is not None:
                conf_records.append(float(step_conf.mean().item()))

    gen_tensor = (
        torch.stack(generated, dim=1)
        if generated
        else torch.empty((B, 0), dtype=torch.long, device=device)
    )
    full_ids = torch.cat([input_ids, gen_tensor], dim=1)

    parsed = [
        parse_structured_tokens(
            gen_tensor[b].tolist(),
            sp,
            hit_think_budget=(controller.hit_budget[b] if controller is not None else False),
        )
        for b in range(B)
    ]
    mean_conf = sum(conf_records) / len(conf_records) if conf_records else None

    return GenerationResult(
        generated_ids=gen_tensor,
        full_ids=full_ids,
        parsed=parsed,
        mean_confidence=mean_conf,
        main_forward_calls=main_calls,
    )


class SpeculativeDecoder:
    """
    Mathematically Exact Speculative Decoding Engine powered by `FaraiForCausalLM`'s
    Multi-Step MTP Drafter.

    Guarantees:
      - `temperature == 0.0` (greedy): bit-for-bit identical output to standard
        autoregressive greedy decoding!
      - `temperature > 0.0` (stochastic): exact lossless distribution equivalence
        to the target model via Leviathan et al. rejection + residual sampling!
    """

    def __init__(self, model: FaraiForCausalLM, draft_len: int = 4):
        if model.mtp_drafter is None:
            raise ValueError("SpeculativeDecoder requires config.use_mtp=True.")
        if draft_len > model.config.local_cache_spec_slack:
            raise ValueError(
                f"draft_len ({draft_len}) exceeds local_cache_spec_slack "
                f"({model.config.local_cache_spec_slack}); increase slack for lossless rollback."
            )
        self.model = model
        self.draft_len = draft_len

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 64,
        attention_mask: Optional[Tensor] = None,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
        temperature: float = 0.0,
        reasoning_effort: Optional[ReasoningEffort] = None,
        stop_on_eos: bool = True,
    ) -> GenerationResult:
        """
        Run speculative generation for batch size 1 (exact KV rollback per step).
        """
        if input_ids.shape[0] != 1:
            raise ValueError(
                "SpeculativeDecoder currently supports batch_size=1 for exact per-step rollback."
            )

        self.model.eval()
        device = input_ids.device
        sp = self.model.config.special_tokens
        drafter = self.model.mtp_drafter
        assert drafter is not None

        kv_cache = HybridKVCache(self.model.config)

        # 1. Prefill prompt -> emit first token `cur_tok`
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            use_cache=True,
            images=images,
            videos=videos,
            audio=audio,
            reasoning_effort=reasoning_effort,
            return_logits=True,
        )
        assert out.logits is not None
        main_calls = 1
        proposed = 0
        accepted_total = 0

        cur_tok, _ = _sample_from_logits(out.logits[:, -1, :], temperature=temperature)
        cur_hidden = out.hidden_states[:, -1:, :]  # (1, 1, D)
        emitted: List[int] = [int(cur_tok.item())]

        if stop_on_eos and emitted[-1] == sp.eos_id:
            gen_t = torch.tensor([emitted], dtype=torch.long, device=device)
            return GenerationResult(
                generated_ids=gen_t,
                full_ids=torch.cat([input_ids, gen_t], dim=1),
                parsed=[parse_structured_tokens(emitted, sp)],
                main_forward_calls=main_calls,
            )

        while len(emitted) < max_new_tokens:
            remaining = max_new_tokens - len(emitted)
            k_draft = min(self.draft_len, remaining)

            # Snapshot KV cache logical length BEFORE verifying [cur_tok, d_1..d_k]
            cache_len_before = kv_cache.seen_tokens

            # 2. Draft k_draft future tokens from MTP drafter (zero MTP prefill!)
            last_layer_cache = kv_cache[-1]
            main_last_kv = last_layer_cache.get_kv(dtype=cur_hidden.dtype)
            draft_tokens, draft_step_logits = drafter.draft(
                last_hidden=cur_hidden,
                first_token=cur_tok.view(1, 1),
                main_last_kv=main_last_kv,
                draft_len=k_draft,
                main_key_valid_mask=last_layer_cache.key_valid_mask,
                temperature=temperature,
                use_full_vocab_logits=(temperature > 0.0),
            )
            proposed += k_draft

            # 3. Single parallel main-model verification over [cur_tok, d_1, ..., d_k]
            verify_ids = torch.cat([cur_tok.view(1, 1), draft_tokens], dim=1)
            verify_out = self.model(
                input_ids=verify_ids,
                kv_cache=kv_cache,
                use_cache=True,
                reasoning_effort=reasoning_effort,
                return_logits=True,
            )
            assert verify_out.logits is not None
            main_calls += 1

            target_logits = verify_out.logits[0]
            target_hiddens = verify_out.hidden_states

            # 4. Exact accept/reject loop
            num_accepted = 0
            bonus_tok: Optional[int] = None

            for i in range(k_draft):
                d_tok = int(draft_tokens[0, i].item())
                if temperature <= 0.0:
                    t_tok = int(target_logits[i].argmax(dim=-1).item())
                    if d_tok == t_tok:
                        num_accepted += 1
                    else:
                        bonus_tok = t_tok
                        break
                else:
                    p_target = F.softmax(target_logits[i].float() / temperature, dim=-1)
                    p_draft = F.softmax(
                        draft_step_logits[i][0, -1, :].float() / temperature, dim=-1
                    )
                    ratio = (p_target[d_tok] / p_draft[d_tok].clamp(min=1e-12)).clamp(max=1.0)
                    u = float(torch.rand((), device=device).item())
                    if u < float(ratio.item()):
                        num_accepted += 1
                    else:
                        residual = (p_target - p_draft).clamp(min=0.0)
                        res_sum = residual.sum()
                        if float(res_sum.item()) > 1e-12:
                            residual = residual / res_sum
                            bonus_tok = int(torch.multinomial(residual, num_samples=1).item())
                        else:
                            bonus_tok = int(torch.multinomial(p_target, num_samples=1).item())
                        break

            accepted_total += num_accepted

            if bonus_tok is None:
                b_t, _ = _sample_from_logits(
                    target_logits[k_draft : k_draft + 1], temperature=temperature
                )
                bonus_tok = int(b_t.item())

            new_emitted = [int(draft_tokens[0, j].item()) for j in range(num_accepted)]
            new_emitted.append(bonus_tok)

            hit_eos = False
            for tid in new_emitted:
                if len(emitted) >= max_new_tokens:
                    break
                emitted.append(tid)
                if stop_on_eos and tid == sp.eos_id:
                    hit_eos = True
                    break

            committed_in_cache = cache_len_before + 1 + num_accepted
            kv_cache.crop(committed_in_cache)

            cur_tok = torch.tensor([bonus_tok], dtype=torch.long, device=device)
            cur_hidden = target_hiddens[:, num_accepted : num_accepted + 1, :]

            if hit_eos:
                break

        gen_t = torch.tensor([emitted], dtype=torch.long, device=device)
        return GenerationResult(
            generated_ids=gen_t,
            full_ids=torch.cat([input_ids, gen_t], dim=1),
            parsed=[parse_structured_tokens(emitted, sp)],
            main_forward_calls=main_calls,
            draft_tokens_proposed=proposed,
            draft_tokens_accepted=accepted_total,
        )
