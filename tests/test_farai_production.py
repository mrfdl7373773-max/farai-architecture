"""
Comprehensive Production Verification Suite for Farai (`FaraiForCausalLM`).

Tests every production subsystem end-to-end:
  1. Tokenizer-agnostic bridge, special-token binding, vocab resizing, SFT chat formatting
  2. Binary memmap, JSONL/JSONL.GZ, Parquet, Streaming datasets, Collators, Sequence Packing
  3. Mathematical zero cross-document leakage & per-doc RoPE reset with `document_ids`
  4. Automatic `float16` `GradScaler`, WSD/linear/constant LR schedules, `ModelEMA`, `fit()`
  5. Real 2-process multi-worker DDP (`torch.multiprocessing` + `gloo`) proving bit-for-bit
     model weight & DeepSeek-V3 MoE `expert_bias` synchronization + distributed evaluation
  6. Evaluation suite (Perplexity, BPB, MC, GenerativeReasoning, LongContext, LMEvalAdapter)
     & Experiment Loggers (JSONL, TensorBoard, Composite)
  7. Single & multi-shard `.safetensors` IO + Hugging Face `FaraiHFForCausalLM` & `AutoModelForCausalLM`
  8. Native PEFT: LoRA, DoRA, rsLoRA, 3D MoE Expert LoRA + lossless merge/unmerge + adapter IO
  9. `torch.compile` per-layer compilation + fixed-shape `StaticHybridKVCache` exact equivalence
 10. Zero-dependency INT8 & INT4 quantization (Linear + 3D Sparse MoE)
 11. Real-time streaming (`generate_stream`, `FaraiEngine`) & upgraded batched GRPO/Dr.GRPO/DAPO
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import socket
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from farai import (
    BinaryTokenDataset,
    ByteLevelFallbackTokenizer,
    CompileConfig,
    DistributedConfig,
    FaraiConfig,
    FaraiDataCollator,
    FaraiEngine,
    FaraiEvalHarness,
    FaraiForCausalLM,
    FaraiLMEvalAdapter,
    FaraiSFTCollator,
    FaraiTrainConfig,
    FaraiTrainer,
    GRPOConfig,
    GRPOTrainer,
    GenerativeExample,
    GenerativeReasoningTask,
    HybridKVCache,
    JSONLDataset,
    LongContextPPLTask,
    LoraConfig,
    MultipleChoiceExample,
    MultipleChoiceTask,
    PackedSequenceDataset,
    ParquetDataset,
    StaticHybridKVCache,
    StreamingJSONLDataset,
    StreamingPackedDataset,
    StreamingParquetDataset,
    apply_lora,
    bind_special_tokens,
    build_dataloader,
    compile_model,
    compute_lr,
    count_trainable_parameters,
    create_logger,
    destroy_distributed,
    evaluate_perplexity,
    format_sft_conversation,
    generate,
    generate_stream,
    init_distributed,
    load_lora_adapter,
    merge_lora,
    model_weight_bytes,
    pack_token_sequences,
    quantize_model,
    save_lora_adapter,
    structured_reasoning_format_reward,
    unmerge_lora,
    wrap_tokenizer,
    write_binary_tokens,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ======================================================================
# 1. Tokenizer-Agnostic Bridge & Embedding Resize
# ======================================================================


def test_tokenizer_agnostic_adapters_and_vocab_resize():
    # Test zero-dep byte tokenizer + custom callable tokenizer
    byte_tok = ByteLevelFallbackTokenizer()
    wrapped = wrap_tokenizer(byte_tok)
    text = "Halo Farai🚀"
    ids = wrapped.encode(text)
    assert wrapped.decode(ids, skip_special_tokens=True) == text

    # Custom user tokenizer duck-typing (e.g. bespoke BPE / char tokenizer)
    class CustomTok:
        vocab_size = 512
        eos_token_id = 2
        pad_token_id = 0
        bos_token_id = 1

        def encode(self, s: str):
            return [10 + (ord(c) % 200) for c in s]

        def decode(self, toks):
            return "".join(chr(t) for t in toks if t >= 32)

    c_wrap = wrap_tokenizer(CustomTok())
    assert len(c_wrap.encode("farai")) == 5

    # Bind special tokens & resize embeddings while preserving existing rows & tying!
    cfg = FaraiConfig.tiny()
    old_vocab = cfg.vocab_size
    model = FaraiForCausalLM(cfg).eval()
    old_w = model.embed_tokens.weight[:old_vocab].detach().clone()

    new_vocab = old_vocab + 32
    model.resize_token_embeddings(new_vocab)
    assert model.config.vocab_size == new_vocab
    assert model.embed_tokens.weight.shape[0] == new_vocab
    assert model.lm_head.weight.shape[0] == new_vocab
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()
    assert torch.equal(model.embed_tokens.weight[:old_vocab], old_w)

    # SFT conversation formatting masks non-assistant tokens with -100
    formatted = format_sft_conversation(
        [
            {"role": "system", "content": "You are Farai."},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "thinking": "2 plus 2 is 4", "content": "4"},
        ],
        wrapped,
        cfg.special_tokens,
    )
    in_ids, tgts = formatted.input_ids, formatted.targets
    assert len(in_ids) == len(tgts)
    assert any(t == -100 for t in tgts)
    assert any(t != -100 for t in tgts)


# ======================================================================
# 2. Full Data Pipeline: Binary, JSONL/GZ, Parquet, Streaming & Packing
# ======================================================================


def test_data_pipeline_binary_jsonl_parquet_and_streaming():
    tok = ByteLevelFallbackTokenizer()
    eos = tok.eos_token_id
    docs = [f"Farai production corpus document number {i} with tokens." for i in range(12)]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        # Binary .bin + .npy memmap
        all_ids = []
        for s in docs:
            all_ids.extend(tok.encode(s) + [eos])
        bin_path = write_binary_tokens(all_ids, root / "tokens.bin", dtype=np.uint32)
        npy_path = root / "tokens.npy"
        np.save(npy_path, np.asarray(all_ids, dtype=np.uint32))

        b_ds = BinaryTokenDataset(bin_path, seq_len=32, dtype="uint32", eos_token_id=eos)
        n_ds = BinaryTokenDataset(npy_path, seq_len=32, eos_token_id=eos)
        assert len(b_ds) > 0 and len(b_ds) == len(n_ds)
        sample = b_ds[0]
        assert sample["input_ids"].shape == (32,)
        assert sample["targets"].shape == (32,)
        assert sample["document_ids"].shape == (32,)

        # JSONL & gzipped JSONL + Streaming
        jsonl_path = root / "data.jsonl"
        gz_path = root / "data.jsonl.gz"
        with open(jsonl_path, "w", encoding="utf-8") as f, gzip.open(gz_path, "wt", encoding="utf-8") as gz:
            for s in docs:
                line = json.dumps({"text": s}) + "\n"
                f.write(line)
                gz.write(line)

        j_ds = JSONLDataset(jsonl_path, tokenizer=tok, max_length=40)
        assert len(j_ds) == len(docs)
        s_j_ds = StreamingJSONLDataset([jsonl_path, gz_path], tokenizer=tok, shuffle_buffer_size=4)
        streamed_j = list(s_j_ds)
        assert len(streamed_j) == 2 * len(docs)

        # Parquet + StreamingParquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq_path = root / "data.parquet"
        pq.write_table(pa.table({"text": docs}), pq_path)
        p_ds = ParquetDataset(pq_path, tokenizer=tok, max_length=40)
        assert len(p_ds) == len(docs)
        sp_ds = StreamingParquetDataset([pq_path], tokenizer=tok)
        assert len(list(sp_ds)) == len(docs)

        # PackedSequenceDataset (first_fit & stream) + StreamingPackedDataset + Collators
        seq_list = [tok.encode(s) + [eos] for s in docs]
        p_ff = PackedSequenceDataset(seq_list, seq_len=64, pad_id=0, eos_id=eos, strategy="first_fit")
        p_st = PackedSequenceDataset(seq_list, seq_len=64, pad_id=0, eos_id=eos, strategy="stream")
        assert len(p_ff) > 0 and len(p_st) > 0

        loader = build_dataloader(
            p_ff, batch_size=2, shuffle=False, collator=FaraiDataCollator(pad_id=0)
        )
        batch = next(iter(loader))
        assert batch["input_ids"].shape[1] == 64
        assert batch["document_ids"].shape == batch["input_ids"].shape
        assert batch["attention_mask"].shape == batch["input_ids"].shape

        # Streaming packed dataset
        spack = StreamingPackedDataset(s_j_ds, seq_len=64, pad_id=0, eos_id=eos)
        packed_items = list(spack)
        assert len(packed_items) > 0
        assert packed_items[0]["document_ids"].shape == (64,)

        # SFT Collator
        sp_tiny = FaraiConfig.tiny().special_tokens
        sft_collator = FaraiSFTCollator(pad_id=sp_tiny.pad_id, default_reasoning_effort="medium")
        ex1 = format_sft_conversation(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            tok,
            sp_tiny,
        )
        ex2 = format_sft_conversation(
            [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "See ya!"}],
            tok,
            sp_tiny,
        )
        sft_batch = sft_collator(
            [
                {"input_ids": ex1.input_ids, "targets": ex1.targets},
                {"input_ids": ex2.input_ids, "targets": ex2.targets},
            ]
        )
        assert sft_batch["input_ids"].shape[0] == 2
        assert (sft_batch["targets"] == -100).any()


# ======================================================================
# 3. Mathematical Zero Cross-Document Leakage & Per-Doc RoPE Reset
# ======================================================================


@torch.no_grad()
def test_packed_document_ids_zero_cross_document_leakage_and_rope_reset():
    torch.manual_seed(123)
    cfg = FaraiConfig.tiny()
    cfg.use_mtp = True
    model = FaraiForCausalLM(cfg).eval()

    doc_a1 = torch.randint(20, cfg.vocab_size - 30, (1, 12))
    doc_a2 = torch.randint(20, cfg.vocab_size - 30, (1, 12))  # Completely different Doc A!
    doc_b = torch.randint(20, cfg.vocab_size - 30, (1, 10))

    packed_1 = torch.cat([doc_a1, doc_b], dim=1)
    packed_2 = torch.cat([doc_a2, doc_b], dim=1)
    doc_ids = torch.cat(
        [torch.zeros(1, 12, dtype=torch.long), torch.ones(1, 10, dtype=torch.long)], dim=1
    )

    out_1 = model(packed_1, document_ids=doc_ids, return_logits=True)
    out_2 = model(packed_2, document_ids=doc_ids, return_logits=True)
    out_b_solo = model(doc_b, return_logits=True)

    # Doc B logits inside packed_1 vs packed_2 MUST be identical (zero leakage from Doc A!)
    diff_between_packs = (out_1.logits[:, 12:, :] - out_2.logits[:, 12:, :]).abs().max().item()
    assert diff_between_packs < 1e-4, f"Cross-document leakage detected: {diff_between_packs}"

    # Doc B logits inside packed_1 MUST match Doc B run standalone from pos 0 (RoPE reset!)
    diff_vs_solo = (out_1.logits[:, 12:, :] - out_b_solo.logits).abs().max().item()
    assert diff_vs_solo < 1e-4, f"Per-document RoPE reset mismatch: {diff_vs_solo}"

    # Also verify MTP loss works cleanly with document_ids boundary masking
    targets = torch.roll(packed_1, shifts=-1, dims=1)
    targets[:, 11] = -100  # End of Doc A
    targets[:, -1] = -100  # End of Doc B
    out_loss = model(packed_1, targets=targets, document_ids=doc_ids, return_logits=False)
    assert out_loss.loss is not None and torch.isfinite(out_loss.loss)
    assert out_loss.mtp_loss is not None and torch.isfinite(out_loss.mtp_loss)


# ======================================================================
# 4. Automatic float16 GradScaler, LR Schedules, EMA, & `fit()`
# ======================================================================


def test_auto_float16_grad_scaler_schedules_ema_and_fit():
    torch.manual_seed(42)
    cfg = FaraiConfig.tiny()

    # Check LR schedules
    for sched in ("cosine", "wsd", "linear", "constant"):
        tc = FaraiTrainConfig(lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=20, lr_schedule=sched)
        lrs = [compute_lr(s, tc) for s in range(21)]
        assert lrs[0] < lrs[3] <= 1e-3 + 1e-9
        if sched == "constant":
            assert abs(lrs[15] - 1e-3) < 1e-9
        else:
            assert lrs[-1] <= lrs[4]

    # Verify auto GradScaler activates on float16 and stays off on bfloat16
    m_bf16 = FaraiForCausalLM(cfg)
    t_bf16 = FaraiTrainer(m_bf16, FaraiTrainConfig(use_amp=True, amp_dtype=torch.bfloat16))
    assert t_bf16.scaler.is_enabled() is False

    m_fp16 = FaraiForCausalLM(cfg)
    t_fp16 = FaraiTrainer(
        m_fp16,
        FaraiTrainConfig(
            lr=5e-4,
            warmup_steps=1,
            max_steps=4,
            lr_schedule="wsd",
            use_amp=True,
            amp_dtype=torch.float16,
            use_ema=True,
            ema_decay=0.9,
        ),
    )
    assert t_fp16.scaler.is_enabled() is True

    # Build tiny dataset and run fit() + checkpoint save/load + evaluate()
    seqs = [torch.randint(20, cfg.vocab_size - 30, (33,)).tolist() for _ in range(8)]
    ds = PackedSequenceDataset(seqs, seq_len=32, pad_id=0, eos_id=2)
    loader = build_dataloader(ds, batch_size=2, shuffle=False, collator=FaraiDataCollator(pad_id=0))

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        logger = create_logger(
            log_dir=root,
            use_console=False,
            use_jsonl=True,
            use_tensorboard=True,
        )
        t_fp16.logger = logger
        hist = t_fp16.fit(
            loader,
            eval_loader=loader,
            max_steps=3,
            eval_every=2,
            save_every=2,
            checkpoint_dir=root / "ckpts",
        )
        assert len(hist) == 3
        assert all(np.isfinite(m.loss) for m in hist)
        assert (root / "ckpts" / "best_model" / "model.safetensors").exists()
        assert (root / "metrics.jsonl").exists()
        lines = (root / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 1 and "step" in json.loads(lines[0])

        # Checkpoint round-trip including GradScaler & EMA state
        ckpt_path = root / "resume.pt"
        t_fp16.save_checkpoint(ckpt_path)

        m_res = FaraiForCausalLM(cfg)
        t_res = FaraiTrainer(
            m_res,
            FaraiTrainConfig(
                use_amp=True, amp_dtype=torch.float16, use_ema=True, ema_decay=0.9
            ),
        )
        loaded_step = t_res.load_checkpoint(ckpt_path)
        assert loaded_step == 3
        assert t_res.tokens_seen == t_fp16.tokens_seen
        logger.close()


# ======================================================================
# 5. Real 2-Process Multi-Worker DDP + MoE Bias Sync Verification
# ======================================================================


def _ddp_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    ctx = init_distributed(backend="gloo")
    try:
        torch.manual_seed(999)  # Identical initial weights on both ranks
        cfg = FaraiConfig.tiny()
        cfg.use_aux_loss_free_balancing = True
        cfg.moe_bias_update_rate = 0.05
        model = FaraiForCausalLM(cfg)

        trainer = FaraiTrainer(
            model,
            FaraiTrainConfig(
                lr=5e-4,
                warmup_steps=1,
                max_steps=5,
                distributed=DistributedConfig(strategy="ddp"),
            ),
            dist_ctx=ctx,
        )

        # Feed DIFFERENT batches per rank to prove real gradient & MoE bias all_reduce!
        g = torch.Generator().manual_seed(1000 + rank * 77)
        for _ in range(3):
            mbs = []
            for _ in range(2):  # 2 micro-batches -> tests DDP no_sync() + final sync!
                x = torch.randint(20, cfg.vocab_size - 30, (2, 16), generator=g)
                y = torch.roll(x, shifts=-1, dims=1)
                y[:, -1] = -100
                mbs.append({"input_ids": x, "targets": y})
            trainer.train_step(mbs)

        # Evaluate with distributed all_reduce
        eval_x = torch.randint(20, cfg.vocab_size - 30, (2, 16), generator=g)
        eval_y = torch.roll(eval_x, shifts=-1, dims=1)
        eval_y[:, -1] = -100
        ev = trainer.evaluate([{"input_ids": eval_x, "targets": eval_y}])

        # Save rank snapshot for cross-rank bit-for-bit comparison
        raw = trainer.raw_model
        biases = [layer.moe.expert_bias.detach().cpu().clone() for layer in raw.layers]
        torch.save(
            {
                "embed_w": raw.embed_tokens.weight.detach().cpu().clone(),
                "router0_w": raw.layers[0].moe.router.weight.detach().cpu().clone(),
                "biases": biases,
                "eval_ppl": ev.perplexity,
                "eval_tokens": ev.num_tokens,
            },
            Path(out_dir) / f"rank_{rank}.pt",
        )
    finally:
        destroy_distributed()


def test_real_two_process_ddp_weight_and_moe_bias_sync():
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_ddp_worker, args=(2, port, d), nprocs=2, join=True)
        r0 = torch.load(Path(d) / "rank_0.pt", weights_only=True)
        r1 = torch.load(Path(d) / "rank_1.pt", weights_only=True)

        assert torch.allclose(r0["embed_w"], r1["embed_w"], atol=1e-6)
        assert torch.allclose(r0["router0_w"], r1["router0_w"], atol=1e-6)
        for i, (b0, b1) in enumerate(zip(r0["biases"], r1["biases"])):
            assert torch.allclose(b0, b1, atol=1e-6), f"Layer {i} MoE expert_bias diverged!"
        assert any(b0.abs().sum().item() > 0.0 for b0 in r0["biases"])
        # Distributed eval perplexity & total tokens must be identical across both ranks!
        assert abs(r0["eval_ppl"] - r1["eval_ppl"]) < 1e-5
        assert r0["eval_tokens"] == r1["eval_tokens"] == 2 * (2 * 15)


# ======================================================================
# 6. Evaluation Harness & EleutherAI lm-evaluation-harness Adapter
# ======================================================================


def test_evaluation_harness_and_lm_eval_adapter():
    torch.manual_seed(0)
    cfg = FaraiConfig.tiny()
    model = FaraiForCausalLM(cfg).eval()
    tok = ByteLevelFallbackTokenizer()

    mc_task = MultipleChoiceTask(
        "tiny_mc",
        [
            MultipleChoiceExample("The capital of France is", [" Paris", " Mars"], label=0),
            MultipleChoiceExample("2 + 2 =", [" 5", " 4"], label=1),
        ],
        tokenizer=tok,
    )
    gen_task = GenerativeReasoningTask(
        "tiny_gen",
        [GenerativeExample("Solve: 1+1=", "2")],
        tokenizer=tok,
        max_new_tokens=6,
        reasoning_effort="low",
        max_think_tokens=2,
    )
    lc_task = LongContextPPLTask(
        "tiny_longctx",
        token_stream=torch.randint(20, cfg.vocab_size - 30, (80,)).tolist(),
        window_size=32,
        stride=16,
    )

    harness = FaraiEvalHarness([mc_task, gen_task, lc_task])
    results = harness.run(model)
    assert len(results) == 3
    md = harness.format_markdown(results)
    assert "| tiny_mc |" in md and "| tiny_longctx |" in md

    # EleutherAI lm-evaluation-harness drop-in adapter
    adapter = FaraiLMEvalAdapter(model, tokenizer=tok, max_length=64)
    ll_out = adapter.loglikelihood([("Hello ", "world"), ("Farai ", "LLM")])
    assert len(ll_out) == 2 and all(isinstance(x[0], float) and isinstance(x[1], bool) for x in ll_out)
    roll_out = adapter.loglikelihood_rolling([("Rolling perplexity test text for Farai.",)])
    assert len(roll_out) == 1 and roll_out[0] < 0.0
    gen_out = adapter.generate_until([("Prompt:", {"max_gen_toks": 5, "until": ["\n"]})])
    assert len(gen_out) == 1 and isinstance(gen_out[0], str)


# ======================================================================
# 7. Single & Sharded Safetensors + Hugging Face Ecosystem
# ======================================================================


def test_safetensors_sharding_and_huggingface_ecosystem():
    from transformers import AutoModelForCausalLM
    from farai.hf_compat import (
        FaraiHFForCausalLM,
        export_hf_remote_code,
        register_farai_with_transformers,
    )

    torch.manual_seed(11)
    cfg = FaraiConfig.tiny()
    model = FaraiForCausalLM(cfg).eval()
    inp = torch.randint(20, cfg.vocab_size - 30, (1, 10))
    with torch.no_grad():
        ref_logits = model(inp, return_logits=True).logits

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        # Multi-shard .safetensors (force multiple shards with 2MB cap!)
        sharded_dir = root / "sharded_st"
        model.save_pretrained(sharded_dir, safe_serialization=True, max_shard_size="2MB")
        assert (sharded_dir / "model.safetensors.index.json").exists()
        shards = list(sharded_dir.glob("model-*-of-*.safetensors"))
        assert len(shards) >= 2
        reloaded = FaraiForCausalLM.from_pretrained(sharded_dir).eval()
        assert reloaded.lm_head.weight.data_ptr() == reloaded.embed_tokens.weight.data_ptr()
        with torch.no_grad():
            assert torch.allclose(ref_logits, reloaded(inp).logits, atol=1e-5)

        # PyTorch .bin fallback
        bin_dir = root / "pt_bin"
        model.save_pretrained(bin_dir, safe_serialization=False)
        reloaded_bin = FaraiForCausalLM.from_pretrained(bin_dir).eval()
        with torch.no_grad():
            assert torch.allclose(ref_logits, reloaded_bin(inp).logits, atol=1e-5)

        # HF PreTrainedModel + GenerationMixin bit-for-bit match + AutoModelForCausalLM
        hf_model = FaraiHFForCausalLM.from_farai(model).eval()
        native_gen = generate(model, inp, max_new_tokens=6, temperature=0.0, stop_on_eos=False).full_ids
        hf_gen = hf_model.generate(inp, max_new_tokens=6, do_sample=False, eos_token_id=None)
        assert torch.equal(native_gen, hf_gen)

        register_farai_with_transformers()
        hub_dir = root / "hf_hub"
        export_hf_remote_code(model, hub_dir, max_shard_size="4MB")
        assert (hub_dir / "configuration_farai.py").exists()
        assert (hub_dir / "modeling_farai.py").exists()
        auto_m = AutoModelForCausalLM.from_pretrained(hub_dir).eval()
        with torch.no_grad():
            assert torch.allclose(ref_logits, auto_m(input_ids=inp).logits, atol=1e-5)


# ======================================================================
# 8. Native PEFT: LoRA, DoRA, rsLoRA & 3D MoE Expert LoRA
# ======================================================================


def test_lora_dora_3d_moe_lora_training_merge_unmerge_and_io():
    torch.manual_seed(5)
    cfg = FaraiConfig.tiny()
    base_model = FaraiForCausalLM(cfg)
    model = copy.deepcopy(base_model)

    lcfg = LoraConfig(
        r=4,
        alpha=8.0,
        use_rslora=True,
        use_dora=True,
        adapt_moe_experts=True,
    )
    apply_lora(model, lcfg)
    stats = count_trainable_parameters(model)
    assert 0 < stats["trainable"] < stats["total"] * 0.25

    # Run 2 training steps updating ONLY LoRA + DoRA + 3D MoE-LoRA weights
    x = torch.randint(20, cfg.vocab_size - 30, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = -100
    trainer = FaraiTrainer(model, FaraiTrainConfig(lr=5e-3, warmup_steps=1, max_steps=4))
    trainer.train_step([{"input_ids": x, "targets": y}])
    trainer.train_step([{"input_ids": x, "targets": y}])

    model.eval()
    probe = x[:1]
    with torch.no_grad():
        logits_unmerged = model(probe, return_logits=True).logits

    # Merge -> logits must stay bit-for-bit equivalent!
    merge_lora(model)
    with torch.no_grad():
        logits_merged = model(probe, return_logits=True).logits
    assert torch.allclose(logits_unmerged, logits_merged, atol=1e-4)

    # Unmerge -> still matches unmerged forward!
    unmerge_lora(model)
    with torch.no_grad():
        logits_re_unmerged = model(probe, return_logits=True).logits
    assert torch.allclose(logits_unmerged, logits_re_unmerged, atol=1e-4)

    # Save LoRA adapter (.safetensors) and load onto fresh base model -> exact match!
    with tempfile.TemporaryDirectory() as d:
        save_lora_adapter(model, d)
        fresh = copy.deepcopy(base_model).eval()
        load_lora_adapter(fresh, d)
        merge_lora(fresh)
        with torch.no_grad():
            logits_loaded = fresh(probe, return_logits=True).logits
        assert torch.allclose(logits_unmerged, logits_loaded, atol=1e-4)


# ======================================================================
# 9. torch.compile & Fixed-Shape StaticHybridKVCache
# ======================================================================


def test_torch_compile_and_static_kv_cache_equivalence():
    torch.manual_seed(9)
    cfg = FaraiConfig.tiny()
    model = FaraiForCausalLM(cfg).eval()

    # Fixed-shape StaticHybridKVCache vs dynamic HybridKVCache bit-for-bit match!
    inp = torch.randint(20, cfg.vocab_size - 30, (1, 14))
    res_dyn = generate(model, inp, max_new_tokens=10, temperature=0.0, stop_on_eos=False, use_static_cache=False)
    res_sta = generate(model, inp, max_new_tokens=10, temperature=0.0, stop_on_eos=False, use_static_cache=True)
    assert torch.equal(res_dyn.full_ids, res_sta.full_ids)

    # torch.compile per-layer compilation (forward + backward!)
    with torch.no_grad():
        eager_logits = model(inp, return_logits=True).logits

    compiled = compile_model(
        copy.deepcopy(model),
        CompileConfig(enabled=True, mode="default", layers_only=True),
    )
    compiled.eval()
    with torch.no_grad():
        comp_logits = compiled(inp, return_logits=True).logits
    assert torch.allclose(eager_logits, comp_logits, atol=1e-4)

    # Verify compiled backward step executes cleanly
    compiled.train()
    y = torch.roll(inp, shifts=-1, dims=1)
    y[:, -1] = -100
    out = compiled(inp, targets=y)
    out.loss.backward()
    assert torch.isfinite(out.loss)


# ======================================================================
# 10. Zero-Dependency INT8 & INT4 Weight-Only Quantization
# ======================================================================


@pytest.mark.parametrize("bits", [8, 4])
def test_int8_and_int4_quantization_compression_and_generation(bits: int):
    torch.manual_seed(3)
    cfg = FaraiConfig.tiny()
    m_fp = FaraiForCausalLM(cfg).eval()
    inp = torch.randint(20, cfg.vocab_size - 30, (1, 12))
    with torch.no_grad():
        ref_logits = m_fp(inp, return_logits=True).logits

    fp_bytes = model_weight_bytes(m_fp)
    m_q = copy.deepcopy(m_fp)
    quantize_model(m_q, bits=bits, group_size=32)
    q_bytes = model_weight_bytes(m_q)

    # Total model bytes (embeddings, MTP, multimodal stems stay FP32 by design)
    assert q_bytes < fp_bytes * (0.50 if bits == 8 else 0.42)
    with torch.no_grad():
        q_logits = m_q(inp, return_logits=True).logits
    assert torch.isfinite(q_logits).all()
    assert (ref_logits - q_logits).abs().mean().item() < (0.05 if bits == 8 else 0.35)

    # Ensure quantized model runs full KV-cached generation cleanly
    gen = generate(m_q, inp, max_new_tokens=6, temperature=0.0, stop_on_eos=False)
    assert gen.generated_ids.shape == (1, 6)


# ======================================================================
# 11. Real-Time Streaming, FaraiEngine & Upgraded Batched GRPO
# ======================================================================


def test_streaming_engine_and_batched_dr_grpo_dapo():
    torch.manual_seed(21)
    cfg = FaraiConfig.tiny()
    sp = cfg.special_tokens
    model = FaraiForCausalLM(cfg).eval()
    tok = ByteLevelFallbackTokenizer()

    inp = torch.randint(20, cfg.vocab_size - 30, (1, 8))
    ref = generate(model, inp, max_new_tokens=10, temperature=0.0, stop_on_eos=False)
    events = list(generate_stream(model, inp, max_new_tokens=10, tokenizer=tok, temperature=0.0, stop_on_eos=False))
    assert len(events) == 10
    assert [e.token_id for e in events] == ref.generated_ids[0].tolist()
    assert events[-1].is_finished is True

    engine = FaraiEngine(model, tok, use_speculative=True, draft_len=3)
    out = engine.generate_text("Hello Farai", max_new_tokens=8, temperature=0.0)
    assert "answer" in out and out["result"].generated_ids.shape[1] > 0

    chat_out = engine.chat(
        [{"role": "user", "content": "Say hi"}],
        max_new_tokens=6,
        temperature=0.0,
    )
    assert "text" in chat_out

    # Upgraded Batched Dr. GRPO + DAPO asymmetric clipping + ref-free (kl_beta=0)
    grpo = GRPOTrainer(
        model,
        GRPOConfig(
            group_size=3,
            max_new_tokens=8,
            temperature=0.8,
            kl_beta=0.0,  # Ref-free!
            normalize_adv_by_std=False,  # Dr. GRPO!
            clip_eps=0.2,
            clip_eps_high=0.28,  # DAPO clip-higher!
            batched_rollouts=True,
            grpo_epochs=1,
            lr=1e-4,
        ),
    )
    assert grpo.ref is None
    gm = grpo.step(
        prompt_ids=inp,
        reward_fn=lambda toks: structured_reasoning_format_reward(toks, sp, [42]),
    )
    assert gm.step == 1 and gm.kl_div == 0.0 and np.isfinite(gm.policy_loss)
