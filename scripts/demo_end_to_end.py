"""
End-to-End Production Demo of Farai (`FaraiForCausalLM`):
  1. Tokenizer-Agnostic Data Pipeline (Packed Sequences with `document_ids`)
  2. Heterogeneous Native Multimodal Forward + SFT Trainer (`FaraiTrainer`)
     with WSD LR schedule, EMA, JSONL logging, and `evaluate()` Perplexity
  3. Parameter-Efficient Fine-Tuning (LoRA + 3D MoE Expert LoRA) & Lossless Merge
  4. Verifiable Reasoning RLVR Step via Batched `GRPOTrainer`
  5. Extended Thinking + Exact MTP Speculative Decoding + Real-Time Streaming
  6. Safetensors Export + Zero-Dependency INT8 Quantization
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from farai import (
    ByteLevelFallbackTokenizer,
    FaraiConfig,
    FaraiDataCollator,
    FaraiEngine,
    FaraiForCausalLM,
    FaraiTrainConfig,
    FaraiTrainer,
    GRPOConfig,
    GRPOTrainer,
    LoraConfig,
    PackedSequenceDataset,
    SpeculativeDecoder,
    apply_lora,
    build_dataloader,
    count_trainable_parameters,
    create_logger,
    generate,
    merge_lora,
    model_weight_bytes,
    quantize_model,
    structured_reasoning_format_reward,
)


def main() -> None:
    torch.manual_seed(7)
    cfg = FaraiConfig.tiny()
    cfg.mtp_use_clustered_head = True
    sp = cfg.special_tokens
    model = FaraiForCausalLM(cfg)

    print(model.summary())

    # 1. Tokenizer-Agnostic Sequence Packing + SFT Trainer + Evaluation
    tok = ByteLevelFallbackTokenizer()
    docs = [
        tok.encode(f"Farai sample document {i}: hybrid 5:1 attention and sparse MoE.") + [sp.eos_id]
        for i in range(16)
    ]
    packed_ds = PackedSequenceDataset(docs, seq_len=64, pad_id=sp.pad_id, eos_id=sp.eos_id)
    loader = build_dataloader(
        packed_ds, batch_size=2, shuffle=True, collator=FaraiDataCollator(pad_id=sp.pad_id)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = create_logger(log_dir=tmpdir, use_console=False, use_jsonl=True)
        trainer = FaraiTrainer(
            model,
            FaraiTrainConfig(
                lr=1e-3,
                warmup_steps=1,
                max_steps=5,
                lr_schedule="wsd",
                use_ema=True,
                ema_decay=0.95,
            ),
            logger=logger,
        )

        # Packed text pretraining step
        history = trainer.fit(loader, eval_loader=loader, max_steps=2, eval_every=2)
        m = history[-1]
        print(
            f"\n[1. Packed SFT Step {m.step}] loss={m.loss:.4f} lm={m.lm_loss:.4f} "
            f"mtp={m.mtp_loss:.4f} tok/s={m.tokens_per_sec:.0f} "
            f"active_experts={m.active_expert_frac * 100:.0f}%"
        )

        # Heterogeneous multimodal batch step
        ids = torch.randint(20, cfg.vocab_size - 30, (2, 12))
        ids[0, 3] = sp.image_pad_id
        targets = torch.roll(ids, shifts=-1, dims=1)
        targets[:, -1] = -100
        mm_m = trainer.train_step(
            [
                {
                    "input_ids": ids,
                    "targets": targets,
                    "images": [[torch.randn(3, 32, 48)], []],
                    "videos": [[], [torch.randn(4, 3, 32, 32)]],
                    "audio": [[torch.randn(8000)], []],
                    "reasoning_effort": "medium",
                }
            ]
        )
        print(
            f"[2. Multimodal Step {mm_m.step}] loss={mm_m.loss:.4f} aux={mm_m.aux_loss:.3f} "
            f"z={mm_m.z_loss:.3f}"
        )

        ev = trainer.evaluate(loader, tokenizer=tok)
        print(
            f"[3. Eval] ppl={ev.perplexity:.2f} bpb={ev.bits_per_byte:.3f} "
            f"acc={ev.token_accuracy * 100:.1f}%"
        )

        # Save & reload via safetensors
        save_dir = Path(tmpdir) / "farai_st"
        model.save_pretrained(save_dir, safe_serialization=True)
        reloaded = FaraiForCausalLM.from_pretrained(save_dir).eval()
        probe = torch.randint(20, cfg.vocab_size - 30, (1, 10))
        with torch.no_grad():
            diff = (model.eval()(probe).logits - reloaded(probe).logits).abs().max().item()
        print(f"[4. Safetensors Round-Trip] max |d_logit| = {diff:.2e}")
        logger.close()

    # 2. Native LoRA + 3D MoE Expert LoRA & Lossless Merge
    lora_model = copy.deepcopy(model)
    apply_lora(lora_model, LoraConfig(r=4, alpha=8.0, adapt_moe_experts=True))
    stats = count_trainable_parameters(lora_model)
    merge_lora(lora_model)
    print(
        f"[5. LoRA + 3D MoE-LoRA] trainable={stats['trainable']:,} / {stats['total']:,} "
        f"({stats['trainable_pct']:.2f}%) -> merged cleanly into base weights"
    )

    # 3. Batched GRPO / RLVR Step (Multimodal!)
    grpo = GRPOTrainer(
        model,
        GRPOConfig(
            group_size=3,
            max_new_tokens=10,
            temperature=0.9,
            grpo_epochs=1,
            lr=1e-4,
            reasoning_effort="low",
            max_think_tokens=4,
            batched_rollouts=True,
        ),
    )
    prompt = torch.randint(20, cfg.vocab_size - 30, (1, 8))
    grpo_m = grpo.step(
        prompt_ids=prompt,
        reward_fn=lambda toks: structured_reasoning_format_reward(toks, sp, [42]),
        images=torch.randn(1, 3, 32, 32),
    )
    print(
        f"[6. Batched GRPO Step {grpo_m.step}] mean_reward={grpo_m.mean_reward:.3f} "
        f"policy_loss={grpo_m.policy_loss:.4f} kl={grpo_m.kl_div:.5f}"
    )

    # 4. Exact Speculative Decoding + Real-Time Streaming + INT8 Quantization
    spec = SpeculativeDecoder(model, draft_len=4)
    gen_sp = spec.generate(prompt, max_new_tokens=12, temperature=0.0, stop_on_eos=False)
    gen_ref = generate(model, prompt, max_new_tokens=12, temperature=0.0, stop_on_eos=False)
    exact_match = bool(torch.equal(gen_sp.generated_ids, gen_ref.generated_ids))
    print(
        f"[7. Speculative Decode] exact_match={exact_match} "
        f"accept_rate={gen_sp.acceptance_rate * 100:.1f}% main_calls={gen_sp.main_forward_calls}"
    )

    engine = FaraiEngine(model, tok)
    streamed = list(engine.stream_text("Hello Farai!", max_new_tokens=8, temperature=0.0))
    print(f"[8. Streaming] yielded {len(streamed)} live StreamEvents (last phase={streamed[-1].phase})")

    q_model = copy.deepcopy(model).eval()
    before_mb = model_weight_bytes(q_model) / (1024**2)
    quantize_model(q_model, bits=8)
    after_mb = model_weight_bytes(q_model) / (1024**2)
    print(f"[9. INT8 Quantization] {before_mb:.2f} MB -> {after_mb:.2f} MB ({before_mb / after_mb:.2f}x smaller)")


if __name__ == "__main__":
    main()
