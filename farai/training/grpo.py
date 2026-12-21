"""
GRPO (Group Relative Policy Optimization) / RLVR Trainer for Farai.

Upgraded for production RL reasoning:
  - **Batched G-Rollout Generation**: samples all G completions in a single
    parallel batched `generate()` pass (`batched_rollouts=True`), dramatically
    accelerating rollout throughput.
  - **AMP + Auto `GradScaler`** for safe `float16` (Colab T4) & `bfloat16` RL.
  - **Dr. GRPO & DAPO Options**:
      * `normalize_adv_by_std=False` activates Dr. GRPO unbiased advantage scaling
      * `clip_eps_high` enables DAPO asymmetric clip-higher exploration
      * `kl_beta == 0.0` skips allocating/evaluating `ref_model` (~50% VRAM savings!)
  - **Distributed MoE bias synchronization** & optional `MetricLogger` hooks.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from ..config import FaraiSpecialTokens
from ..generation.budget import parse_structured_tokens
from ..generation.speculative import generate
from ..model import FaraiForCausalLM
from ..modules.multimodal import AudioInput, ImageInput, VideoInput
from ..modules.reasoning import ReasoningEffort
from .distributed import all_reduce_mean, unwrap_model
from .logging import MetricLogger
from .losses import gather_per_token_logprobs

# Reward callback: takes (generated_token_ids: List[int]) -> scalar float reward
RewardFn = Callable[[List[int]], float]


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 32
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps: float = 0.2
    clip_eps_high: Optional[float] = None  # DAPO asymmetric clip-higher (defaults to clip_eps)
    kl_beta: float = 0.04  # Set 0.0 to disable reference model and save ~50% VRAM
    value_loss_coef: float = 0.1
    grpo_epochs: int = 2
    lr: float = 1e-5
    grad_clip: float = 1.0
    reasoning_effort: Optional[ReasoningEffort] = "medium"
    max_think_tokens: Optional[int] = None
    normalize_adv_by_std: bool = True  # Set False for Dr. GRPO (removes std bias)
    batched_rollouts: bool = True  # Parallel G-rollout generation in one forward batch
    use_amp: bool = False
    amp_dtype: torch.dtype = torch.bfloat16
    use_grad_scaler: Optional[bool] = None


@dataclass
class GRPOStepMetrics:
    step: int
    mean_reward: float
    reward_std: float
    policy_loss: float
    kl_div: float
    value_loss: float
    mean_gen_len: float
    think_format_rate: float

    def to_dict(self):
        return asdict(self)


def structured_reasoning_format_reward(
    token_ids: List[int],
    special_tokens: FaraiSpecialTokens,
    target_answer_tokens: Optional[Sequence[int]] = None,
) -> float:
    """
    Built-in verifiable reward combining:
      - +0.3 if the rollout uses well-formed `<|think_start|> ... <|think_end|>`
      - +0.2 if non-empty answer follows thinking
      - +1.0 if `target_answer_tokens` appears cleanly in the parsed answer
    """
    reward = 0.0
    has_start = special_tokens.think_start_id in token_ids
    has_end = special_tokens.think_end_id in token_ids
    if has_start and has_end:
        if token_ids.index(special_tokens.think_start_id) < token_ids.index(
            special_tokens.think_end_id
        ):
            reward += 0.3

    parsed = parse_structured_tokens(token_ids, special_tokens)
    if parsed.answer_ids:
        reward += 0.2
        if target_answer_tokens is not None:
            t_list = list(target_answer_tokens)
            n = len(t_list)
            for i in range(len(parsed.answer_ids) - n + 1):
                if parsed.answer_ids[i : i + n] == t_list:
                    reward += 1.0
                    break
    return reward


class GRPOTrainer:
    """
    End-to-end Group Relative Policy Optimization (RLVR / Dr. GRPO / DAPO)
    trainer for `FaraiForCausalLM`.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        cfg: GRPOConfig,
        ref_model: Optional[FaraiForCausalLM] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        logger: Optional[MetricLogger] = None,
    ):
        self.policy = policy_model
        self.cfg = cfg
        self.logger = logger

        raw_policy = unwrap_model(policy_model)
        if cfg.kl_beta > 0.0:
            if ref_model is None:
                self.ref: Optional[FaraiForCausalLM] = copy.deepcopy(raw_policy)  # type: ignore[arg-type]
            else:
                self.ref = ref_model
            self.ref.eval()
            for p in self.ref.parameters():
                p.requires_grad_(False)
        else:
            self.ref = None

        trainable = [p for p in self.policy.parameters() if p.requires_grad]
        self.optimizer = optimizer or torch.optim.AdamW(
            trainable, lr=cfg.lr, weight_decay=0.0
        )

        dev_type = next(self.policy.parameters()).device.type
        scaler_enabled = (
            cfg.use_grad_scaler
            if cfg.use_grad_scaler is not None
            else (cfg.use_amp and cfg.amp_dtype == torch.float16 and dev_type in ("cuda", "cpu"))
        )
        self.scaler = torch.amp.GradScaler(
            device=dev_type if dev_type in ("cuda", "cpu") else "cpu",
            enabled=bool(scaler_enabled),
        )
        self.global_step = 0

    @property
    def raw_policy(self) -> FaraiForCausalLM:
        return unwrap_model(self.policy)  # type: ignore[return-value]

    @staticmethod
    def _repeat_media_for_group(media, group_size: int):
        if media is None:
            return None
        if isinstance(media, Tensor):
            reps = [group_size] + [1] * (media.ndim - 1)
            return media.repeat(*reps)
        return [list(media[0]) for _ in range(group_size)]

    def _compute_completion_logprobs(
        self,
        model: nn.Module,
        full_ids: Tensor,
        prompt_len: int,
        need_values: bool = False,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        comp_targets = full_ids[:, prompt_len:]
        L_comp = comp_targets.shape[1]
        out = model(
            input_ids=full_ids[:, :-1],
            use_cache=False,
            images=images,
            videos=videos,
            audio=audio,
            reasoning_effort=self.cfg.reasoning_effort,
            return_logits=True,
            return_reasoning_heads=need_values,
        )
        assert out.logits is not None
        comp_logits = out.logits[:, -L_comp:, :]
        lp = gather_per_token_logprobs(comp_logits, comp_targets, softcap=None)

        vals = None
        if need_values and out.reasoning is not None:
            vals = out.reasoning.values[:, -L_comp:]
        return lp, vals

    def step(
        self,
        prompt_ids: Tensor,
        reward_fn: RewardFn,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
    ) -> GRPOStepMetrics:
        """
        Execute one GRPO RLVR optimization step on a single prompt `(1, T_p)`.
        """
        if prompt_ids.shape[0] != 1:
            raise ValueError("GRPOTrainer.step expects a single prompt tensor (1, T_p).")

        device = prompt_ids.device
        dev_type = device.type
        G = self.cfg.group_size
        sp = self.raw_policy.config.special_tokens

        g_images = self._repeat_media_for_group(images, G)
        g_videos = self._repeat_media_for_group(videos, G)
        g_audio = self._repeat_media_for_group(audio, G)

        # 1. Sample G rollouts (batched parallel or sequential)
        self.policy.eval()
        rollout_ids_list: List[List[int]] = []
        rewards_list: List[float] = []
        think_ok = 0

        if self.cfg.batched_rollouts and G > 1:
            gen = generate(
                model=self.raw_policy,
                input_ids=prompt_ids.expand(G, -1).contiguous(),
                max_new_tokens=self.cfg.max_new_tokens,
                images=g_images,
                videos=g_videos,
                audio=g_audio,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                reasoning_effort=self.cfg.reasoning_effort,
                max_think_tokens=self.cfg.max_think_tokens,
                stop_on_eos=True,
            )
            for i in range(G):
                raw_toks = gen.generated_ids[i].tolist()
                # Trim tokens after first EOS for clean per-rollout length & scoring
                if sp.eos_id in raw_toks:
                    raw_toks = raw_toks[: raw_toks.index(sp.eos_id) + 1]
                rollout_ids_list.append(raw_toks)
                rewards_list.append(float(reward_fn(raw_toks)))
                if sp.think_start_id in raw_toks and sp.think_end_id in raw_toks:
                    think_ok += 1
        else:
            for _ in range(G):
                gen = generate(
                    model=self.raw_policy,
                    input_ids=prompt_ids,
                    max_new_tokens=self.cfg.max_new_tokens,
                    images=images,
                    videos=videos,
                    audio=audio,
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                    reasoning_effort=self.cfg.reasoning_effort,
                    max_think_tokens=self.cfg.max_think_tokens,
                    stop_on_eos=True,
                )
                toks = gen.generated_ids[0].tolist()
                rollout_ids_list.append(toks)
                rewards_list.append(float(reward_fn(toks)))
                if sp.think_start_id in toks and sp.think_end_id in toks:
                    think_ok += 1

        max_comp = max(1, max(len(r) for r in rollout_ids_list))
        prompt_len = prompt_ids.shape[1]

        comp_tensor = torch.full((G, max_comp), sp.pad_id, dtype=torch.long, device=device)
        comp_mask = torch.zeros((G, max_comp), dtype=torch.float32, device=device)
        for i, toks in enumerate(rollout_ids_list):
            if toks:
                comp_tensor[i, : len(toks)] = torch.tensor(toks, dtype=torch.long, device=device)
                comp_mask[i, : len(toks)] = 1.0

        full_ids = torch.cat([prompt_ids.expand(G, -1), comp_tensor], dim=1)

        # 2. Group-relative advantage normalization (GRPO or Dr. GRPO)
        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
        mean_r = rewards.mean()
        std_r = rewards.std(unbiased=False)
        if self.cfg.normalize_adv_by_std:
            advantages = (rewards - mean_r) / (std_r + 1e-6)
        else:
            advantages = rewards - mean_r

        # 3. Old-policy & optional frozen reference log-probs
        with torch.no_grad():
            with torch.autocast(device_type=dev_type, dtype=self.cfg.amp_dtype, enabled=self.cfg.use_amp):
                old_lp, _ = self._compute_completion_logprobs(
                    self.raw_policy,
                    full_ids,
                    prompt_len,
                    need_values=False,
                    images=g_images,
                    videos=g_videos,
                    audio=g_audio,
                )
                ref_lp = None
                if self.ref is not None and self.cfg.kl_beta > 0.0:
                    ref_lp, _ = self._compute_completion_logprobs(
                        self.ref,
                        full_ids,
                        prompt_len,
                        need_values=False,
                        images=g_images,
                        videos=g_videos,
                        audio=g_audio,
                    )

        # 4. GRPO clipped surrogate + optional unbiased Schulman KL updates
        self.policy.train()
        denom = comp_mask.sum().clamp(min=1.0)
        last_policy_loss = 0.0
        last_kl = 0.0
        last_val_loss = 0.0

        clip_low = 1.0 - self.cfg.clip_eps
        clip_high = 1.0 + (
            self.cfg.clip_eps_high if self.cfg.clip_eps_high is not None else self.cfg.clip_eps
        )
        train_value = (
            self.raw_policy.reasoning_heads is not None and self.cfg.value_loss_coef > 0.0
        )

        for _ in range(self.cfg.grpo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev_type, dtype=self.cfg.amp_dtype, enabled=self.cfg.use_amp):
                new_lp, pred_vals = self._compute_completion_logprobs(
                    self.policy,
                    full_ids,
                    prompt_len,
                    need_values=train_value,
                    images=g_images,
                    videos=g_videos,
                    audio=g_audio,
                )

                log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv = advantages.unsqueeze(1)

                surr1 = ratio * adv
                surr2 = ratio.clamp(clip_low, clip_high) * adv
                policy_obj = torch.minimum(surr1, surr2)
                policy_loss = -(policy_obj * comp_mask).sum() / denom
                total_loss = policy_loss

                if ref_lp is not None and self.cfg.kl_beta > 0.0:
                    ref_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
                    kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0
                    kl_mean = (kl_per_tok * comp_mask).sum() / denom
                    total_loss = total_loss + self.cfg.kl_beta * kl_mean
                    last_kl = float(kl_mean.detach().float().item())
                else:
                    last_kl = 0.0

                if train_value and pred_vals is not None:
                    target_val = rewards.unsqueeze(1).expand_as(pred_vals)
                    val_loss = ((pred_vals - target_val).pow(2) * comp_mask).sum() / denom
                    total_loss = total_loss + self.cfg.value_loss_coef * val_loss
                    last_val_loss = float(val_loss.detach().float().item())

            if self.scaler.is_enabled():
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            self.raw_policy.update_moe_biases(sync_distributed=True)
            last_policy_loss = float(policy_loss.detach().float().item())

        self.global_step += 1
        metrics = GRPOStepMetrics(
            step=self.global_step,
            mean_reward=all_reduce_mean(float(mean_r.item()), device=device),
            reward_std=float(std_r.item()),
            policy_loss=all_reduce_mean(last_policy_loss, device=device),
            kl_div=all_reduce_mean(last_kl, device=device),
            value_loss=all_reduce_mean(last_val_loss, device=device),
            mean_gen_len=sum(len(r) for r in rollout_ids_list) / float(G),
            think_format_rate=think_ok / float(G),
        )
        if self.logger is not None:
            self.logger.log_metrics(metrics.to_dict(), step=self.global_step, prefix="grpo")
        return metrics
