"""
Comprehensive automated verification suite for Farai.
Uses stdlib `unittest` (also pytest-compatible) so it runs out-of-the-box.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from farai import (
    GRPOConfig,
    GRPOTrainer,
    HybridKVCache,
    FaraiConfig,
    FaraiTrainConfig,
    FaraiTrainer,
    FaraiForCausalLM,
    SpeculativeDecoder,
    ThinkingBudgetController,
    chunked_cross_entropy_loss,
    generate,
    parse_structured_tokens,
    structured_reasoning_format_reward,
)
from farai.modules import MultimodalRotaryEmbedding, VectorizedSparseMoE


class TestFaraiV2(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_01_config_validation_and_presets(self) -> None:
        # Invalid head divisibility must raise
        with self.assertRaises(ValueError):
            FaraiConfig(num_heads=7, num_kv_heads=4)
        with self.assertRaises(ValueError):
            FaraiConfig(head_dim=33)
        with self.assertRaises(ValueError):
            FaraiConfig(global_partial_rotary_factor=0.0)
        with self.assertRaises(ValueError):
            FaraiConfig(num_experts=4, num_experts_per_tok=8)

        # All presets must validate & have consistent parameter accounting
        for name in ("tiny", "small", "base_3b", "farai_32b_a4b", "farai_120b_a12b"):
            cfg = getattr(FaraiConfig, name)()
            est = cfg.estimate_params()
            self.assertGreater(est["total"], est["active_backbone"])
            self.assertGreater(est["active_backbone"], 0)

        # Verify analytical estimate matches instantiated tiny model within 1%
        tiny_cfg = FaraiConfig.tiny()
        tiny_model = FaraiForCausalLM(tiny_cfg)
        counts = tiny_model.parameter_count()
        rel_err = abs(counts["total"] - counts["actual_total"]) / counts["actual_total"]
        self.assertLess(rel_err, 0.015, f"Estimate mismatch: {counts}")

    def test_02_rope_3d_collapses_to_1d_and_yarn_scales(self) -> None:
        rope = MultimodalRotaryEmbedding(head_dim=64, base=10_000.0, partial_rotary_factor=0.5)
        pos_1d = torch.arange(12).unsqueeze(0)  # (1, 12)
        pos_3d = pos_1d.unsqueeze(1).expand(1, 3, 12).contiguous()  # (1, 3, 12)

        c1, s1 = rope(pos_1d, dtype=torch.float32)
        c3, s3 = rope(pos_3d, dtype=torch.float32)
        self.assertEqual((c1 - c3).abs().max().item(), 0.0)
        self.assertEqual((s1 - s3).abs().max().item(), 0.0)

        # YaRN scaling changes low-freq wavelengths & sets attention_mscale > 1
        yarn = MultimodalRotaryEmbedding(
            head_dim=64, base=1_000_000.0, partial_rotary_factor=0.25, scaling_factor=4.0
        )
        self.assertGreater(yarn.attention_mscale, 1.0)
        cy, sy = yarn(pos_3d, dtype=torch.float32)
        self.assertEqual(cy.shape, (1, 1, 12, 16))
        self.assertTrue(torch.isfinite(cy).all() and torch.isfinite(sy).all())

    def test_03_cached_vs_full_equivalence_beyond_sliding_window(self) -> None:
        cfg = FaraiConfig.tiny()
        cfg.sliding_window_size = 12
        cfg.local_cache_spec_slack = 4
        model = FaraiForCausalLM(cfg).eval()

        seq_len = 30  # 2.5x sliding_window_size!
        x = torch.randint(20, cfg.vocab_size - 30, (2, seq_len))

        with torch.no_grad():
            full_out = model(x, use_cache=False, return_logits=True)
            kv = HybridKVCache(cfg)
            step_logits = []
            for t in range(seq_len):
                o = model(x[:, t : t + 1], kv_cache=kv, use_cache=True, return_logits=True)
                step_logits.append(o.logits)
            cached_logits = torch.cat(step_logits, dim=1)

        max_diff = (full_out.logits - cached_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"Cached vs full mismatch: {max_diff}")

        # Verify local layers stayed strictly bounded at W + slack while global saw all 30
        summary = kv.summary()
        self.assertEqual(summary["seen_tokens"], seq_len)
        self.assertEqual(summary["local_stored_len"], cfg.sliding_window_size + cfg.local_cache_spec_slack)
        self.assertEqual(summary["global_stored_len"], seq_len)

    def test_04_int8_global_kv_cache_savings_and_accuracy(self) -> None:
        cfg_fp = FaraiConfig.tiny()
        cfg_fp.kv_cache_quant = "none"
        cfg_q = FaraiConfig.tiny()
        cfg_q.kv_cache_quant = "int8"

        model_fp = FaraiForCausalLM(cfg_fp).eval()
        model_q = FaraiForCausalLM(cfg_q).eval()
        model_q.load_state_dict(model_fp.state_dict())

        x = torch.randint(20, cfg_fp.vocab_size - 30, (1, 32))
        with torch.no_grad():
            kv_fp = HybridKVCache(cfg_fp)
            kv_q = HybridKVCache(cfg_q)
            out_fp = model_fp(x[:, :-1], kv_cache=kv_fp, use_cache=True, return_logits=True)
            out_fp = model_fp(x[:, -1:], kv_cache=kv_fp, use_cache=True, return_logits=True)
            out_q = model_q(x[:, :-1], kv_cache=kv_q, use_cache=True, return_logits=True)
            out_q = model_q(x[:, -1:], kv_cache=kv_q, use_cache=True, return_logits=True)

        cos_sim = F.cosine_similarity(
            out_fp.logits[:, -1, :], out_q.logits[:, -1, :], dim=-1
        ).item()
        self.assertGreater(cos_sim, 0.995)
        self.assertLess(kv_q.summary()["global_bytes"], kv_fp.summary()["global_bytes"] * 0.4)

    def test_05_left_padding_invariance_and_zero_nan_backward(self) -> None:
        cfg = FaraiConfig.tiny()
        model = FaraiForCausalLM(cfg).eval()

        seq = torch.randint(20, cfg.vocab_size - 30, (1, 10))
        pad = torch.full((1, 4), cfg.special_tokens.pad_id, dtype=torch.long)
        padded = torch.cat([pad, seq], dim=1)
        mask = torch.tensor([[0, 0, 0, 0] + [1] * 10], dtype=torch.bool)

        with torch.no_grad():
            l_single = model(seq, return_logits=True).logits[:, -1, :]
            l_padded = model(padded, attention_mask=mask, return_logits=True).logits[:, -1, :]

        diff = (l_single - l_padded).abs().max().item()
        self.assertLess(diff, 1e-4, f"Left padding shifted logits by {diff}")

        # Verify backward pass with left-padding produces zero NaNs
        model.train()
        targets = padded.clone()
        targets[:, :4] = -100
        out = model(padded, attention_mask=mask, targets=targets)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name}")

    def test_06_moe_aux_loss_normalized_and_aux_loss_free_bias_update(self) -> None:
        cfg = FaraiConfig.tiny()
        cfg.num_experts = 8
        cfg.num_experts_per_tok = 4
        moe = VectorizedSparseMoE(cfg)

        # At exact uniform routing (zero router weights & zero bias), aux_loss must be 1.0 (NOT K=4!)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.expert_bias.zero_()
            # Give slight deterministic tie-break spread across all 8 experts for uniform top-1
            x = torch.randn(1, 256, cfg.dim)
            # Uniform logits -> p_mean = 1/E for all experts, so E * sum(f * 1/E) = sum(f) = 1.0!
            _, stats = moe(x)
        self.assertAlmostEqual(stats.aux_loss.item(), 1.0, places=5)

        # Test DeepSeek-V3 aux-loss-free dynamic bias balancing
        moe.train()
        moe.reset_load_accumulators()
        with torch.no_grad():
            # Force heavy bias onto expert 0 so it gets overloaded
            moe.router.weight.zero_()
            moe.router.weight[0].fill_(2.0)
            moe.expert_bias.zero_()
        x_imb = torch.ones(2, 32, cfg.dim)
        _, st_before = moe(x_imb)
        self.assertGreater(st_before.load_max_ratio, 1.5)
        moe.update_expert_bias(rate=0.05)
        # Overloaded expert 0 must have its bias reduced (< 0)
        self.assertLess(moe.expert_bias[0].item(), 0.0)

        # Test padding mask excludes padded tokens cleanly
        token_mask = torch.ones(2, 32, dtype=torch.bool)
        token_mask[:, :8] = False
        out_masked, _ = moe(x_imb, token_mask=token_mask)
        self.assertEqual(out_masked[:, :8, :].abs().max().item(), 0.0)

    def test_07_chunked_ce_matches_dense_ce_and_gradients(self) -> None:
        h1 = torch.randn(2, 20, 64, requires_grad=True)
        w1 = torch.randn(512, 64, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)

        targets = torch.randint(0, 512, (2, 20))
        targets[:, :5] = -100

        # Dense reference with fp32 softcap
        logits_dense = torch.tanh(F.linear(h1, w1).float() / 30.0) * 30.0
        loss_dense = F.cross_entropy(logits_dense.reshape(-1, 512), targets.reshape(-1), ignore_index=-100)
        loss_dense.backward()

        # Chunked version with tiny chunk size = 7
        loss_chunked = chunked_cross_entropy_loss(
            h2, w2, targets, softcap=30.0, chunk_size=7, ignore_index=-100
        )
        loss_chunked.backward()

        self.assertLess(abs(loss_dense.item() - loss_chunked.item()), 1e-5)
        self.assertLess((h1.grad - h2.grad).abs().max().item(), 1e-5)
        self.assertLess((w1.grad - w2.grad).abs().max().item(), 1e-5)

    def test_08_gradient_checkpointing_equivalence(self) -> None:
        cfg_no = FaraiConfig.tiny()
        cfg_no.gradient_checkpointing = False
        cfg_ck = FaraiConfig.tiny()
        cfg_ck.gradient_checkpointing = True

        m_no = FaraiForCausalLM(cfg_no).train()
        m_ck = FaraiForCausalLM(cfg_ck).train()
        m_ck.load_state_dict(m_no.state_dict())

        x = torch.randint(20, cfg_no.vocab_size - 30, (2, 12))
        y = torch.randint(20, cfg_no.vocab_size - 30, (2, 12))

        o_no = m_no(x, targets=y)
        o_no.loss.backward()
        o_ck = m_ck(x, targets=y)
        o_ck.loss.backward()

        self.assertLess(abs(o_no.loss.item() - o_ck.loss.item()), 1e-5)
        max_gdiff = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m_no.parameters(), m_ck.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        self.assertLess(max_gdiff, 1e-4)

    def test_09_clustered_vocab_head_live_gradients_and_mtp_ignore_mask(self) -> None:
        cfg = FaraiConfig.tiny()
        cfg.mtp_use_clustered_head = True
        model = FaraiForCausalLM(cfg).train()

        x = torch.randint(20, cfg.vocab_size - 30, (2, 14))
        y = x.clone()
        y[:, :4] = -100  # ignored prefix

        out = model(x, targets=y)
        self.assertIsNotNone(out.mtp_cluster_loss)
        self.assertGreater(out.mtp_cluster_loss.item(), 0.0)
        out.loss.backward()

        # cluster_proj MUST receive live non-zero gradients (fixed v1 bug!)
        c_grad = model.mtp_drafter.clustered_head.cluster_proj.weight.grad
        self.assertIsNotNone(c_grad)
        self.assertGreater(c_grad.norm().item(), 0.0)

        # Verify _fuse_inputs zero-masks -100 tokens (does NOT look up token 0)
        with torch.no_grad():
            model.mtp_drafter.embed_tokens.weight[0].fill_(100.0)
            h_dummy = torch.zeros(1, 2, cfg.dim)
            t_neg = torch.tensor([[-100, -100]])
            t_zero = torch.tensor([[0, 0]])
            f_neg = model.mtp_drafter._fuse_inputs(h_dummy, t_neg)
            f_zero = model.mtp_drafter._fuse_inputs(h_dummy, t_zero)
            self.assertEqual(f_neg.abs().max().item(), 0.0)
            self.assertGreater(f_zero.abs().max().item(), 1e-3)

    def test_10_heterogeneous_multimodal_splicing_and_backward(self) -> None:
        cfg = FaraiConfig.tiny()
        sp = cfg.special_tokens
        model = FaraiForCausalLM(cfg).train()

        # Batch of 3 completely different multimodal compositions:
        #   Sample 0: 2 images with DIFFERENT dynamic aspect ratios spliced at <|image_pad|>
        #   Sample 1: text-only (0 images, 0 videos, 0 audio)
        #   Sample 2: 1 video (4 frames 32x32) + 1 audio clip (16000 samples) prepended
        ids = torch.randint(20, cfg.vocab_size - 30, (3, 10))
        ids[0, 2] = sp.image_pad_id
        ids[0, 6] = sp.image_pad_id
        targets = ids.clone()

        images = [
            [torch.randn(3, 32, 64), torch.randn(3, 48, 32)],  # dynamic sizes!
            [],
            [],
        ]
        videos = [[], [], [torch.randn(4, 3, 32, 32)]]
        audio = [[], [], [torch.randn(16_000)]]

        out = model(ids, targets=targets, images=images, videos=videos, audio=audio)
        self.assertTrue(torch.isfinite(out.loss))
        self.assertEqual(out.position_ids_3d.shape[1], 3)
        out.loss.backward()

        # Confirm gradients flowed into BOTH vision stem AND audio stem!
        self.assertGreater(model.multimodal.vision.patch_embed.weight.grad.norm().item(), 0.0)
        self.assertGreater(model.multimodal.audio.conv1.weight.grad.norm().item(), 0.0)

    def test_11_intra_image_bidirectional_and_causal_text_masking(self) -> None:
        cfg = FaraiConfig.tiny()
        cfg.multimodal_bidirectional_vision = True
        model = FaraiForCausalLM(cfg).eval()

        img_a = torch.randn(1, 3, 32, 32)  # 2x2 merged patches = 4 visual tokens
        img_b = img_a.clone()
        img_b[:, :, 16:, 16:] += 5.0  # perturb bottom-right patch ONLY

        txt_a = torch.tensor([[100, 101, 102, 103]])
        txt_b = torch.tensor([[100, 101, 102, 999]])  # perturb last text token ONLY

        with torch.no_grad():
            h_a = model(txt_a, images=img_a).hidden_states
            h_b = model(txt_a, images=img_b).hidden_states
            h_t = model(txt_b, images=img_a).hidden_states

        # 1. Top-left image token (index 0) MUST see bottom-right image token (bidirectional!)
        self.assertGreater((h_a[:, 0] - h_b[:, 0]).abs().max().item(), 1e-4)
        # 2. Image tokens (indices 0..3) MUST NOT see future text token change (causal!)
        self.assertLess((h_a[:, :4] - h_t[:, :4]).abs().max().item(), 1e-5)

    def test_12_audio_logmel_amplitude_invariance(self) -> None:
        cfg = FaraiConfig.tiny()
        model = FaraiForCausalLM(cfg).eval()
        wav = torch.randn(8000)
        with torch.no_grad():
            e1 = model.multimodal.audio.encode_audio(wav)
            e2 = model.multimodal.audio.encode_audio(wav * 100.0)
        self.assertLess((e1 - e2).abs().max().item(), 1e-4)

    def test_13_speculative_decoding_greedy_exact_match_and_stochastic(self) -> None:
        cfg = FaraiConfig.tiny()
        cfg.sliding_window_size = 10
        cfg.local_cache_spec_slack = 8
        model = FaraiForCausalLM(cfg).eval()

        prompt = torch.randint(20, cfg.vocab_size - 30, (1, 12))
        max_new = 18  # pushes well past sliding_window_size=10!

        ref = generate(model, prompt, max_new_tokens=max_new, temperature=0.0, stop_on_eos=False)
        spec_dec = SpeculativeDecoder(model, draft_len=4)
        spec = spec_dec.generate(prompt, max_new_tokens=max_new, temperature=0.0, stop_on_eos=False)

        self.assertTrue(
            torch.equal(ref.generated_ids, spec.generated_ids),
            f"Greedy spec mismatch:\nref ={ref.generated_ids}\nspec={spec.generated_ids}",
        )
        self.assertGreater(spec.draft_tokens_proposed, 0)

        # Stochastic lossless speculative decoding must also execute cleanly
        spec_st = spec_dec.generate(prompt, max_new_tokens=10, temperature=0.8, stop_on_eos=False)
        self.assertEqual(spec_st.generated_ids.shape, (1, 10))

    def test_14_thinking_budget_controller_and_structured_parser(self) -> None:
        cfg = FaraiConfig.tiny()
        sp = cfg.special_tokens

        # Effort = off blocks think_start_id
        ctrl_off = ThinkingBudgetController(sp, effort="off", batch_size=1)
        logits = torch.zeros(1, cfg.vocab_size)
        proc = ctrl_off.process_logits(logits)
        self.assertEqual(proc[0, sp.think_start_id].item(), float("-inf"))

        # Budget enforcement forces <|think_end|> cleanly at max_think_tokens=3
        ctrl = ThinkingBudgetController(sp, max_think_tokens=3, min_think_tokens=1, batch_size=1)
        ctrl.observe_tokens(torch.tensor([sp.think_start_id]))
        for _ in range(3):
            ctrl.observe_tokens(torch.tensor([50]))
        forced = ctrl.process_logits(torch.zeros(1, cfg.vocab_size))
        self.assertEqual(int(forced.argmax(dim=-1).item()), sp.think_end_id)
        self.assertTrue(ctrl.hit_budget[0])

        # Structured parser cleanly separates thinking, tool calls, and answer
        seq = [
            sp.think_start_id, 100, 101, sp.think_end_id,
            sp.tool_call_start_id, 200, 201, sp.tool_call_end_id,
            300, 301, sp.eos_id, 999,
        ]
        parsed = parse_structured_tokens(seq, sp, hit_think_budget=True)
        self.assertEqual(parsed.thinking_ids, [100, 101])
        self.assertEqual(parsed.tool_call_spans, [[200, 201]])
        self.assertEqual(parsed.answer_ids, [300, 301])
        self.assertTrue(parsed.hit_think_budget)

    def test_15_trainer_overfit_and_checkpoint_roundtrip(self) -> None:
        cfg = FaraiConfig.tiny()
        model = FaraiForCausalLM(cfg)
        trainer = FaraiTrainer(
            model,
            FaraiTrainConfig(lr=2e-3, warmup_steps=2, max_steps=10, weight_decay=0.01),
        )

        x = torch.randint(20, cfg.vocab_size - 30, (2, 12))
        y = torch.roll(x, shifts=-1, dims=1)
        y[:, -1] = -100

        m0 = trainer.train_step([{"input_ids": x, "targets": y}])
        for _ in range(5):
            m_last = trainer.train_step([{"input_ids": x, "targets": y}])

        self.assertLess(m_last.lm_loss, m0.lm_loss)
        self.assertEqual(m_last.step, 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "farai.pt"
            trainer.save_checkpoint(ckpt)
            model2 = FaraiForCausalLM(cfg)
            trainer2 = FaraiTrainer(model2, FaraiTrainConfig(lr=2e-3))
            loaded_step = trainer2.load_checkpoint(ckpt)
            self.assertEqual(loaded_step, 6)
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.equal(p1, p2))

    def test_16_grpo_rlvr_text_and_multimodal(self) -> None:
        cfg = FaraiConfig.tiny()
        sp = cfg.special_tokens
        model = FaraiForCausalLM(cfg)
        grpo = GRPOTrainer(
            model,
            GRPOConfig(
                group_size=3,
                max_new_tokens=8,
                temperature=1.0,
                grpo_epochs=1,
                lr=1e-4,
                reasoning_effort="low",
                max_think_tokens=4,
            ),
        )
        prompt = torch.randint(20, cfg.vocab_size - 30, (1, 6))
        reward_fn = lambda toks: structured_reasoning_format_reward(toks, sp, [42])

        # Text-only GRPO step
        st_txt = grpo.step(prompt, reward_fn=reward_fn)
        self.assertTrue(torch.isfinite(torch.tensor(st_txt.policy_loss)))
        self.assertGreaterEqual(st_txt.kl_div, -1e-5)

        # Multimodal (image + text) GRPO step
        img = torch.randn(1, 3, 32, 32)
        st_mm = grpo.step(prompt, reward_fn=reward_fn, images=img)
        self.assertTrue(torch.isfinite(torch.tensor(st_mm.policy_loss)))
        self.assertEqual(st_mm.step, 2)

    def test_17_mtp_training_accelerates_speculative_decoding(self) -> None:
        """Prove end-to-end MTP training raises draft acceptance & saves main forward calls."""
        cfg = FaraiConfig.tiny()
        cfg.depth = 3
        cfg.global_layer_every = 3
        cfg.num_experts = 4
        cfg.num_experts_per_tok = 2
        cfg.mtp_num_steps = 3
        model = FaraiForCausalLM(cfg)
        trainer = FaraiTrainer(model, FaraiTrainConfig(lr=5e-3, warmup_steps=2, max_steps=30, weight_decay=0.0))

        # Simple repeating token cycle: [100, 101, 102, 103, ...]
        pattern = torch.tensor([[100, 101, 102, 103] * 6], dtype=torch.long)  # (1, 24)
        x = pattern[:, :-1]
        y = pattern[:, 1:]

        for _ in range(25):
            trainer.train_step([{"input_ids": x, "targets": y}])

        model.eval()
        prompt = pattern[:, :6]
        ref = generate(model, prompt, max_new_tokens=16, temperature=0.0, stop_on_eos=False)
        spec = SpeculativeDecoder(model, draft_len=3).generate(
            prompt, max_new_tokens=16, temperature=0.0, stop_on_eos=False
        )
        # Exact match + genuinely higher acceptance + fewer main forward passes!
        self.assertTrue(torch.equal(ref.generated_ids, spec.generated_ids))
        self.assertGreater(spec.acceptance_rate, 0.5)
        self.assertLess(spec.main_forward_calls, ref.main_forward_calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
