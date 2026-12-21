# Farai (`FaraiForCausalLM`)

**A Production-Ready, Strictly Tokenizer-Agnostic, Native Multimodal & Reasoning Sparse-MoE Transformer Architecture in Pure PyTorch.**

Farai upgrades `FaraiForCausalLM` into a complete, open-source training, fine-tuning, evaluation, and inference stack ready for GitHub and Hugging Face Hub — while keeping core dependencies minimal (`torch>=2.5.0` + `numpy>=1.24.0`), preserving 100% of its core architectural invariants, and **never forcing users into any single tokenizer**.

---

## Architecture Highlights

### Core Model (`FaraiForCausalLM`)
- **Hybrid 5:1 Attention**: 5 Sliding-Window Local GQA layers per 1 Global K=V Shared GQA layer (with learned per-head **Attention Sinks**, QK-RMSNorm, and native SDPA `enable_gqa=True`), keeping local KV cache strictly bounded `O(W + slack)`.
- **Unified 3D M-RoPE + Proportional RoPE (p-RoPE) + YaRN**: Single interleaved rotary module handling 1D text, dynamic aspect-ratio images, multi-frame video, and audio (collapsing identically to 1D RoPE for text), with 25% rotated / 75% NoPE tail on global layers and NTK-by-parts YaRN context scaling.
- **Block-Level Attention Residuals (AttnRes)**: Scale-consistent depth-wise learned attention over block representations (`embed_norm` + sandwich RMSNorm powered by native fused `F.rms_norm`).
- **Vectorized Fused-3D Sparse MoE**: All experts stored in two contiguous 3D tensors (`w_gate_up`, `w_down`) with auto `torch._grouped_mm` on CUDA, **DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias Balancing** (automatically `all_reduce`-synchronized across DDP/FSDP ranks!), properly normalized top-1 Switch aux loss (`== 1.0` at uniform), and Router Z-Loss.
- **Native Multimodal Stems**: Zero-dependency `DynamicVisionStem` (16×16 patch + 2×2 spatial merger, intra-image bidirectional attention, video temporal pooling) and differentiable `NativeAudioStem` (Log-Mel spectrogram + Conv1D, amplitude/phase invariant) spliced per-sample with 3D `(t, h, w)` coordinates.
- **Multi-Step Unrolled MTP Drafter**: Built-in Multi-Token Prediction module (with `TrainedClusteredVocabHead` & `cluster_routing_loss`) powering mathematically exact greedy & stochastic **Speculative Decoding** (`SpeculativeDecoder`) with lossless `HybridKVCache.crop()` rollback.
- **Native Reasoning Stack**: Structured `<|think_start|> ... <|think_end|>` control tokens, `ThinkingBudgetController` (`off`/`low`/`medium`/`high`), Process Value & Confidence heads, and a batched **GRPO / Dr. GRPO / DAPO** RLVR trainer.

### Production Stack

| Subsystem | Module | Key Capabilities |
|---|---|---|
| **Tokenizer-Agnostic Bridge** | `farai.tokenizer` | Bring ANY tokenizer: Hugging Face `AutoTokenizer`, `tiktoken`, `sentencepiece`, custom callables, or zero-dep `ByteLevelFallbackTokenizer`. Includes `bind_special_tokens()`, `resize_token_embeddings()`, and `format_sft_conversation()`. |
| **Data Pipeline & Packing** | `farai.data` | Zero-copy memmap `.bin`/`.npy`, `.jsonl`/`.jsonl.gz`, `.parquet` (map-style & rank/worker-sharded streaming), First-Fit & Stream **Sequence Packing** with exact block-diagonal `document_ids` attention isolation, per-document RoPE reset, and cross-document MTP masking, plus `FaraiDataCollator` & `FaraiSFTCollator`. |
| **Multi-GPU DDP & FSDP2/FSDP1** | `farai.training.distributed` | `torchrun`-ready `init_distributed()`, DDP with automatic `no_sync()` on grad-accum micro-batches, PyTorch **FSDP2 (`fully_shard`)** + FSDP1 fallback, distributed MoE `expert_bias` `all_reduce`, and rank-0 safe DCP full state-dict checkpointing. |
| **Auto `float16` `GradScaler`** | `farai.training.trainer` | Automatic `torch.amp.GradScaler` whenever `use_amp=True` and `amp_dtype=torch.float16` (protects Colab T4 / V100!) with unscale-before-clip, overflow skip detection, WSD/Cosine/Linear/Constant LR schedules, auto-fused CUDA AdamW, `ModelEMA`, `evaluate()`, `fit()`, and rotating checkpoints. |
| **Evaluation & Experiment Logging** | `farai.evaluation`, `farai.training.logging` | Exact token-weighted Perplexity, BPB, Top-1 accuracy (DDP/FSDP all-reduced), `MultipleChoiceTask`, `GenerativeReasoningTask`, `LongContextPPLTask`, `FaraiLMEvalAdapter` (EleutherAI `lm-evaluation-harness`), plus Console, JSONL, TensorBoard, and WandB loggers. |
| **Safetensors & HF Ecosystem** | `farai.io`, `farai.hf_compat` | Single & multi-shard `.safetensors` (automatic tied-weight deduplication + `model.safetensors.index.json`), `FaraiHFForCausalLM(PreTrainedModel, GenerationMixin)` compatible with `transformers` **v4 & v5**, `FaraiHFCache`, `AutoModelForCausalLM` registration, and `export_hf_remote_code()` (`trust_remote_code=True`). |
| **Native PEFT (LoRA / DoRA / 3D MoE-LoRA)** | `farai.peft` | Zero-dependency LoRA, **DoRA**, **rsLoRA**, and native **3D MoE Expert LoRA** (`LoRAMoEAdapter`) directly on fused `w_gate_up`/`w_down`, with bit-for-bit `merge_lora()` / `unmerge_lora()` and `.safetensors` adapter save/load (preserving `expert_bias`). |
| **`torch.compile` & Static KV Cache** | `farai.compile`, `farai.modules.cache` | Compile-clean branchless masks & losses, per-layer or full-model `compile_model()`, and fixed-shape `StaticHybridKVCache` for CUDA Graphs / `reduce-overhead` decode. |
| **Quantization & Real-Time Streaming** | `farai.quantization`, `farai.generation.streaming` | Zero-dependency INT8 per-channel & INT4 group-wise weight-only quantization (`QuantizedLinear` + `QuantizedSparseMoE`), plus `generate_stream()` (`StreamEvent` with live `thinking`/`answer`/`tool` phase tracking) and `FaraiEngine`. |

---

## Verified Model Presets & Benchmarks

Measured live via `python scripts/benchmark.py` (exact analytical counts verified against instantiated models):

| Preset | Total Params | Active / Tok | Embeddings | MoE Total | BF16 Weights | BF16 + AdamW |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 6.2M | 2.1M | 0.8M | 3.3M | 12 MB | 95 MB |
| `small` | 21.6M | 6.6M | 2.1M | 14.2M | 41 MB | 330 MB |
| `base_3b` | 3.42B | 678.4M | 201.3M | 2.89B | 6.4 GB | 51.0 GB |
| `farai_32b_a4b` | 32.61B | 3.96B | 805.3M | 29.91B | 60.7 GB | 485.9 GB |
| `farai_120b_a12b` | 121.31B | 11.41B | 1.34B | 114.57B | 226.0 GB | 1807.6 GB |

**Measured Production Benchmarks (CPU 4-Thread):**
- **Fused-3D Sparse MoE** (128 experts, top-8, dim=512): decode 1 tok `2.66 ms` | prefill 512 tok `73.97 ms` (auto uses `torch._grouped_mm` on CUDA bf16/fp16).
- **Bounded 5:1 Hybrid KV Cache** (window=32, 160 tok): **1.62×** smaller in FP32, **4.05×** smaller with INT8 global KV (`158.6 KB` vs `642.8 KB`), plus fixed-shape `StaticHybridKVCache`.
- **Sequence Packing (First-Fit + `document_ids`)**: token utilization jumps from **21.2% → 96.2%** (**4.55×** fewer forward slots) with proven `< 1e-4` zero cross-document leakage.
- **Zero-Dep Quantization (`tiny` FP32 → INT8 / INT4)**: **2.16×** smaller in INT8 (`mean |Δlogit| = 0.0082`, `100%` top-1 agreement) and **2.62×** smaller in INT4 (`mean |Δlogit| = 0.0713`, `100%` top-1 agreement); compression approaches ~4× (INT8) / ~7× (INT4) on 3B–120B presets where MoE dominates weights.
- **Automated Verification**: **29 / 29 tests passing** (`17` core architectural invariants + `12` production tests including real 2-process DDP!).

---

## Repository Layout

```text
farai/
├── pyproject.toml                 # packaging (minimal core deps + optional extras)
├── LICENSE                        # Apache-2.0
├── CONTRIBUTING.md
├── .gitignore
├── .github/workflows/ci.yml       # GitHub Actions CI (Python 3.10–3.12)
├── farai/
│   ├── __init__.py                # Public API surface
│   ├── config.py                  # FaraiConfig, FaraiSpecialTokens, JSON/pretrained IO, memory estimator
│   ├── io.py                      # Single & multi-shard .safetensors + tied-weight dedup + .bin fallback
│   ├── losses.py                  # Compile-clean Chunked CE, cluster_routing_loss, GRPO logprobs
│   ├── model.py                   # FaraiDecoderLayer & FaraiForCausalLM (packed document_ids + resize_vocab)
│   ├── tokenizer.py               # Strictly tokenizer-agnostic adapter + SFT chat formatter + byte fallback
│   ├── compile.py                 # torch.compile per-layer & full-model integration
│   ├── hf_compat.py               # Hugging Face PreTrainedModel (v4 & v5) + FaraiHFCache + Hub export
│   ├── quantization.py            # Zero-dep INT8 & INT4 weight-only quantization (Linear + 3D MoE)
│   ├── data/                      # Binary memmap, JSONL/GZ, Parquet, Streaming, Packing & Collators
│   ├── peft/                      # Native LoRA, DoRA, rsLoRA & 3D MoE Expert LoRA + adapter IO
│   ├── evaluation/                # Distributed Perplexity/BPB, Eval Harness & EleutherAI lm-eval adapter
│   ├── generation/                # ThinkingBudgetController, exact SpeculativeDecoder, generate_stream & FaraiEngine
│   ├── modules/                   # Norm, 3D M-RoPE/YaRN, AttnRes, Hybrid & Static KV Cache, Attention, MoE, MM, MTP, Reasoning
│   └── training/                  # Distributed (DDP/FSDP2/FSDP1), Loggers (TB/WandB/JSONL), FaraiTrainer (GradScaler/EMA/WSD), GRPOTrainer
├── scripts/
│   ├── prepare_data.py            # Tokenize JSONL/Parquet/text -> zero-copy .bin shards with ANY tokenizer
│   ├── train.py                   # Single-GPU, Colab T4 fp16, & multi-GPU torchrun DDP/FSDP2 training CLI
│   ├── evaluate.py                # Perplexity / BPB / Accuracy CLI
│   ├── generate.py                # Streaming, speculative, quantized & LoRA inference CLI
│   ├── export_hf.py               # Export Farai (+ optional merged LoRA) to Hugging Face Hub format
│   ├── benchmark.py               # Reproducible benchmark suite
│   └── demo_end_to_end.py         # Full 9-stage production demo
└── tests/
    ├── test_farai.py              # 17 core architectural invariant tests
    └── test_farai_production.py # 12 production stack tests (incl. real 2-process DDP)
```

---

## Installation

```bash
# Minimal core (torch + numpy only, 100% tokenizer-agnostic)
pip install -e .

# Full production extras (safetensors, transformers, pyarrow, tensorboard, wandb, pytest)
pip install -e ".[all]"
```

---

## Quick Start

### 1. Plug In ANY Tokenizer You Prefer

```python
from farai import FaraiConfig, FaraiForCausalLM, bind_special_tokens, ByteLevelFallbackTokenizer

# Use ANY tokenizer:
#   - Hugging Face:  tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
#   - OpenAI:        tok = tiktoken.get_encoding("o200k_base")
#   - SentencePiece: tok = spm.SentencePieceProcessor(model_file="sp.model")
#   - Zero-dep demo: tok = ByteLevelFallbackTokenizer()
tok = ByteLevelFallbackTokenizer()

cfg = FaraiConfig.tiny()
bind_special_tokens(tok, cfg)  # Automatically aligns vocab_size & special control token IDs
model = FaraiForCausalLM(cfg)
```

### 2. CLI End-to-End Pipeline (Single GPU, Colab T4 `fp16`, or Multi-GPU `torchrun`)

```bash
# 1. Tokenize JSONL / JSONL.GZ / Parquet / text into zero-copy memmap .bin shards
python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# 2a. Colab T4 float16 (auto GradScaler!) + LoRA + 3D MoE Expert LoRA
python scripts/train.py \
    --preset small \
    --train-data data/shards/train.bin \
    --val-data data/shards/val.bin \
    --dtype fp16 \
    --lora --lora-moe \
    --max-steps 500 \
    --eval-every 100 \
    --output-dir runs/t4_lora

# 2b. Multi-GPU FSDP2 pretraining with WSD LR schedule, torch.compile & TensorBoard
torchrun --nproc_per_node=4 scripts/train.py \
    --preset base_3b \
    --train-data data/shards/train.bin \
    --val-data data/shards/val.bin \
    --distributed fsdp2 \
    --dtype bf16 \
    --lr-schedule wsd \
    --compile \
    --tb-dir runs/tb \
    --output-dir runs/base_3b

# 3. Evaluate Perplexity / BPB / Top-1 Accuracy
python scripts/evaluate.py --model runs/base_3b/final_model --data data/shards/val.bin --tokenizer byte

# 4. Stream generation (with optional INT4 quantization & speculative decoding)
python scripts/generate.py --model runs/base_3b/final_model --tokenizer byte \
    --prompt "Explain sparse MoE:" --stream --quantize int4

# 5. Export to Hugging Face Hub (sharded .safetensors + trust_remote_code=True)
python scripts/export_hf.py --model runs/base_3b/final_model --output-dir exported_hf/farai-3b --max-shard-size 4GB
```

### 3. Native LoRA / DoRA / 3D MoE Expert LoRA & Hugging Face Hub

```python
from farai import LoraConfig, apply_lora, merge_lora, save_lora_adapter
from farai.hf_compat import FaraiHFForCausalLM, export_hf_remote_code

apply_lora(model, LoraConfig(r=16, alpha=32.0, use_dora=True, adapt_moe_experts=True))
# ... train with FaraiTrainer ...
save_lora_adapter(model, "checkpoints/my_lora")
merge_lora(model)  # Lossless bit-for-bit merge into base + 3D MoE weights!

# Native HF .generate() with bounded 5:1 HybridKVCache
hf_model = FaraiHFForCausalLM.from_farai(model)
out = hf_model.generate(input_ids, max_new_tokens=64, do_sample=True, top_p=0.9)

# Export Hub-ready repo with auto_map
export_hf_remote_code(model, "exported_hf/farai", max_shard_size="4GB")
```

---

## Running Tests & Benchmarks

```bash
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
