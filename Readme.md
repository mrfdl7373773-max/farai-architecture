

[CI](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fmrfdl7373773-max%2Ffarai-architecture%2Factions)



[License: Apache 2.0](https://www.google.com/search?q=LICENSE)

**English** | [Bahasa Indonesia](README.id.md)

---

## Overview

**Farai** (`FaraiForCausalLM`, `v1.0.0`) is an end-to-end open-source LLM framework designed for research, experimentation, and scalable pretraining — running smoothly from a single Google Colab T4 GPU up to multi-GPU FSDP2 clusters.

- **Minimal core dependencies**: `torch>=2.5.0` and `numpy>=1.24.0`.
- **Strictly tokenizer-agnostic**: plug in Hugging Face `AutoTokenizer`, `tiktoken`, `SentencePiece`, custom callables, or the built-in zero-dependency `ByteLevelFallbackTokenizer`.
- **Full lifecycle included**: data sharding & sequence packing, pretraining (DDP/FSDP2/FSDP1 + auto `float16` `GradScaler`), PEFT (`LoRA`/`DoRA`/`rsLoRA`/`3D MoE-LoRA`), RLVR (`GRPO`/`Dr. GRPO`/`DAPO`), evaluation, quantization (`INT8`/`INT4`), speculative decoding, streaming, and Hugging Face Hub export.

---

## Architecture



### Core Components

- **5:1 Hybrid Attention** — Five sliding-window local GQA layers per global K=V shared GQA layer (final layer always global) with learned per-head attention sinks, QK-RMSNorm, non-affine V-Norm, and native SDPA `enable_gqa=True`.
- **3D M-RoPE + p-RoPE + YaRN** — Single interleaved rotary module covering 1D text (collapses identically to 1D RoPE), dynamic aspect-ratio images, video, and audio, with 25% rotated / 75% NoPE tail on global layers.
- **Vectorized Fused-3D Sparse MoE** — All experts stored in two contiguous 3D tensors (`w_gate_up`, `w_down`) using `torch._grouped_mm` on CUDA (AMP `bf16`/`fp16`-safe), DeepSeek-V3 auxiliary-loss-free dynamic `expert_bias` (`all_reduce`-synced across ranks), normalized top-1 Switch aux loss (`1.0` at uniform), and Router Z-Loss.
- **Native Multimodal Stems** — Patch-based `DynamicVisionStem` (16×16 patches + 2×2 spatial merger, bidirectional intra-image attention) and differentiable `NativeAudioStem` (Log-Mel + Conv1D), no external ViT encoder required.
- **Multi-Step MTP & Reasoning Stack** — Unrolled Multi-Token Prediction drafter powering exact greedy/stochastic speculative decoding with `HybridKVCache.crop()`, plus structured `<|think_start|> ... <|think_end|>` control tokens, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), and batched `GRPOTrainer` (Dr. GRPO / DAPO).

### Production Stack

| Subsystem | Module | Capabilities |
|---|---|---|
| **Tokenizer Bridge** | `farai.tokenizer` | `AutoTokenizer`, `tiktoken`, `SentencePiece`, custom callables, `ByteLevelFallbackTokenizer`, `bind_special_tokens(tok, cfg)`, `format_sft_conversation()` |
| **Data & Packing** | `farai.data` | Memmap `.bin`/`.npy`, `.jsonl`/`.jsonl.gz`, `.parquet`, streaming, First-Fit Sequence Packing with `document_ids` isolation and RoPE reset |
| **Training & Distributed** | `farai.training` | `FaraiTrainer` (auto `float16` `GradScaler`, WSD/Cosine LR, `ModelEMA`, rotating checkpoints), DDP/`no_sync()`, FSDP2/FSDP1, `GRPOTrainer` |
| **Logging & Evaluation** | `farai.evaluation`, `farai.training.logging` | Distributed Perplexity/BPB/Accuracy, `FaraiLMEvalAdapter` (`lm-evaluation-harness`), Console, JSONL, TensorBoard (`tb_dir`), WandB |
| **PEFT & Quantization** | `farai.peft`, `farai.quantization` | Zero-dep LoRA, DoRA, rsLoRA, AMP-safe 3D MoE Expert LoRA (`merge_lora()`/`unmerge_lora()`), INT8/INT4 weight-only quantization |
| **Serving & HF Hub** | `farai.io`, `farai.hf_compat`, `farai.generation` | Sharded `.safetensors`, `transformers` v4/v5 `PreTrainedModel` + `FaraiHFCache`, `StaticHybridKVCache`, `torch.compile`, `generate_stream()` |

---

## Model Presets & Benchmarks

Exact parameter counts verified via `python scripts/benchmark.py`:

| Preset | Total Params | Active / Tok | Embeddings | MoE Total | BF16 Weights | BF16 + AdamW |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 6.2M | 2.1M | 0.8M | 3.3M | 12 MB | 95 MB |
| `small` | 21.6M | 6.6M | 2.1M | 14.2M | 41 MB | 330 MB |
| `base_3b` | 3.42B | 678.4M | 201.3M | 2.89B | 6.4 GB | 51.0 GB |
| `farai_32b_a4b` | 32.61B | 3.96B | 805.3M | 29.91B | 60.7 GB | 485.9 GB |
| `farai_120b_a12b` | 121.31B | 11.41B | 1.34B | 114.57B | 226.0 GB | 1807.6 GB |

**Measured Benchmarks:**

- **Fused-3D Sparse MoE** (128E, top-8, dim=512, CPU 4-thread): decode 1 tok `2.66 ms` · prefill 512 tok `73.97 ms` (auto `torch._grouped_mm` on CUDA `bf16`/`fp16`).
- **5:1 Hybrid KV Cache** (window=32, 160 tok): **1.62×** smaller (FP32) · **4.05×** smaller with INT8 global KV (`158.6 KB` vs `642.8 KB`).
- **Sequence Packing** (First-Fit + `document_ids`): token utilization **21.2% → 96.2%** (**4.55×** fewer forward slots) with `< 1e-4` cross-document leakage.
- **Weight-Only Quantization** (`tiny` FP32 → INT8 / INT4): **2.16×** smaller INT8 (`mean |Δlogit| = 0.0082`, `100%` top-1) · **2.62×** smaller INT4 (`mean |Δlogit| = 0.0713`, `100%` top-1).
- **End-to-End Verification** (Colab T4, Python 3.13): **29 / 29 pytest passed** (including real 2-process DDP) · **9 / 9** `demo_end_to_end.py` stages passed (`safetensors max |Δlogit| = 0.00e+00`, `speculative exact_match = True`).

---

## Installation

```bash
git clone https://github.com/mrfdl7373773-max/farai-architecture.git
cd farai-architecture

# Minimal core (torch + numpy only)
pip install -e .

# Full production extras (safetensors, transformers, pyarrow, tensorboard, wandb, pytest)
pip install -e ".[all]"
```

---

## Quick Start

### Python API

```python
from farai import FaraiConfig, FaraiForCausalLM, bind_special_tokens, ByteLevelFallbackTokenizer

tok = ByteLevelFallbackTokenizer()  # Or AutoTokenizer / tiktoken / SentencePiece
cfg = FaraiConfig.tiny()
bind_special_tokens(tok, cfg)       # Aligns vocab_size & control token IDs
model = FaraiForCausalLM(cfg)
```

### CLI Pipeline

```bash
# 1. Tokenize JSONL / JSONL.GZ / Parquet / text into .bin memmap shards
python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# 2a. Single GPU / Colab T4 (auto fp16 GradScaler + LoRA + 3D MoE Expert LoRA)
python scripts/train.py \
    --preset tiny \
    --train-data data/shards/train.bin \
    --val-data data/shards/val.bin \
    --tokenizer byte \
    --dtype fp16 \
    --lora --lora-moe \
    --max-steps 500 \
    --eval-every 200 \
    --tb-dir runs/tb \
    --output-dir runs/t4_lora

# 2b. Multi-GPU FSDP2 pretraining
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

# 3. Evaluate & generate (effort: off | low | medium | high)
python scripts/evaluate.py --model runs/base_3b/final_model --data data/shards/val.bin --tokenizer byte
python scripts/generate.py --model runs/base_3b/final_model --tokenizer byte \
    --prompt "Explain sparse MoE:" --effort off --stream --quantize int4

# 4. Export to Hugging Face Hub format
python scripts/export_hf.py --model runs/base_3b/final_model --output-dir exported_hf/farai-3b --max-shard-size 4GB
```

### Tests & Benchmarks

```bash
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

---

## Project Structure

```text
farai-architecture/
├── .github/workflows/ci.yml
├── assets/
│   ├── banner.jpg
│   └── architecture.jpg
├── pyproject.toml
├── LICENSE
├── CONTRIBUTING.md
├── farai/
│   ├── config.py · io.py · losses.py · model.py · tokenizer.py
│   ├── compile.py · hf_compat.py · quantization.py
│   ├── data/            # .bin, JSONL, Parquet, Streaming, Packing & Collators
│   ├── peft/            # LoRA, DoRA, rsLoRA & 3D MoE Expert LoRA
│   ├── evaluation/      # PPL/BPB, Eval Harness & lm-eval adapter
│   ├── generation/      # ThinkingBudgetController, SpeculativeDecoder, Streaming
│   ├── modules/         # Norm, 3D M-RoPE/YaRN, AttnRes, Cache, Attention, MoE, MM, MTP, Reasoning
│   └── training/        # DDP/FSDP2/FSDP1, Loggers, FaraiTrainer, GRPOTrainer
├── scripts/             # prepare_data, train, evaluate, generate, export_hf, benchmark, demo_end_to_end
└── tests/               # test_farai.py (17) · test_farai_production.py (12)
```

---

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
Licensed under the **Apache License 2.0** — see [LICENSE](https://www.google.com/search?q=LICENSE).
