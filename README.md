&lt;div align=&quot;center&quot;&gt;

# Farai (`FaraiForCausalLM`)

**A Modular, Strictly Tokenizer-Agnostic, Native Multimodal & Reasoning Sparse-MoE Transformer Framework in Pure PyTorch.**

*Framework Transformer Sparse-MoE Multimodal & Reasoning yang Modular, Bebas Tokenizer, dan Siap Produksi — dibangun murni dengan PyTorch.*

&lt;p&gt;
  &lt;a href=&quot;https://github.com/mrfdl7373773-max/farai-architecture/actions&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white&quot; alt=&quot;CI&quot;&gt;&lt;/a&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Version-v1.0.0-6E40C9?style=flat-square&quot; alt=&quot;Version v1.0.0&quot;&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white&quot; alt=&quot;Python 3.10+&quot;&gt;
  &lt;img src=&quot;https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white&quot; alt=&quot;PyTorch 2.5+&quot;&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Tests-29%20passed-2ea44f?style=flat-square&amp;logo=pytest&amp;logoColor=white&quot; alt=&quot;Tests: 29 passed&quot;&gt;
  &lt;a href=&quot;LICENSE&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/License-Apache%202.0-0969DA?style=flat-square&quot; alt=&quot;License: Apache 2.0&quot;&gt;&lt;/a&gt;
&lt;/p&gt;

&lt;p&gt;
  &lt;a href=&quot;#english&quot;&gt;&lt;b&gt;🇬🇧 English&lt;/b&gt;&lt;/a&gt;
  &amp;nbsp;&amp;nbsp;•&amp;nbsp;&amp;nbsp;
  &lt;a href=&quot;#bahasa-indonesia&quot;&gt;&lt;b&gt;🇮🇩 Bahasa Indonesia&lt;/b&gt;&lt;/a&gt;
  &amp;nbsp;&amp;nbsp;•&amp;nbsp;&amp;nbsp;
  &lt;a href=&quot;#-installation--quick-start&quot;&gt;Quick Start&lt;/a&gt;
  &amp;nbsp;&amp;nbsp;•&amp;nbsp;&amp;nbsp;
  &lt;a href=&quot;#-verified-model-presets--benchmarks&quot;&gt;Benchmarks&lt;/a&gt;
  &amp;nbsp;&amp;nbsp;•&amp;nbsp;&amp;nbsp;
  &lt;a href=&quot;#-repository-layout&quot;&gt;Repo Layout&lt;/a&gt;
&lt;/p&gt;

&lt;/div&gt;

---

&lt;a id=&quot;english&quot;&gt;&lt;/a&gt;

## 🇬🇧 English

**Farai** (`FaraiForCausalLM`, `v1.0.0`) is an open-source, end-to-end LLM architecture and production stack designed for research, experimentation, and scalable training — from a free **Google Colab T4** GPU up to multi-GPU **FSDP2** clusters.

> [!TIP]
> **Minimal Core, Maximum Freedom:** Core dependencies stay intentionally tiny (`torch>=2.5.0` and `numpy>=1.24.0`), and you are **never locked into any single tokenizer**. Plug in Hugging Face `AutoTokenizer`, `tiktoken`, SentencePiece, a custom callable, or the built-in zero-dependency `ByteLevelFallbackTokenizer`.

### Overview of Capabilities

| Pillar | What You Get |
|---|---|
| **Architecture** | Hybrid 5:1 Attention (SWA + Global K=V Shared GQA), 3D M-RoPE + p-RoPE + YaRN, Block AttnRes, Vectorized Fused-3D Sparse MoE |
| **Multimodal** | Native `DynamicVisionStem` (images & video) + `NativeAudioStem` (Log-Mel + Conv1D) spliced with 3D `(t, h, w)` coordinates |
| **Reasoning & Decoding** | `<\|think_start\|> ... <\|think_end\|>`, `ThinkingBudgetController`, Multi-Step MTP Speculative Decoding, GRPO / Dr. GRPO / DAPO |
| **Training & Scale** | Auto `float16` `GradScaler` (Colab T4 / V100), DDP, FSDP2/FSDP1, `torch.compile`, Sequence Packing, WSD/Cosine LR, `ModelEMA` |
| **Adaptation & Deployment** | Native LoRA / DoRA / rsLoRA / **3D MoE Expert LoRA**, INT8/INT4 weight-only quantization, streaming engine, HF v4/v5 export |

### Architecture Flow

```mermaid
flowchart LR
    subgraph Inputs["Multimodal Inputs (3D t, h, w)"]
        T["Text Tokens<br/>(Any Tokenizer)"]
        V["Images / Video<br/>DynamicVisionStem"]
        A["Audio Waveforms<br/>NativeAudioStem"]
    end

    T --> E["Token Embeddings + embed_norm"]
    V --> E
    A --> E

    subgraph Block["FaraiDecoderLayer × N (Block AttnRes + Sandwich RMSNorm)"]
        direction TB
        ATT["Hybrid 5:1 Attention<br/>5× Local SWA GQA + 1× Global K=V GQA<br/>(Attention Sinks • QK-RMSNorm • 3D M-RoPE + p-RoPE + YaRN)"]
        MOE["Fused-3D Sparse MoE<br/>w_gate_up / w_down (torch._grouped_mm)<br/>DeepSeek-V3 Bias Balancing + Router Z-Loss"]
        ATT --> MOE
    end

    E --> Block
    Block --> H1["LM Head / Clustered Vocab Head"]
    Block --> H2["Multi-Step MTP Drafter<br/>(SpeculativeDecoder)"]
    Block --> H3["Process Value & Confidence Heads<br/>(GRPO / Dr. GRPO / DAPO)"]
```

### ✨ Architecture Highlights

#### Core Model (`FaraiForCausalLM`)

- **Hybrid 5:1 Attention** — 5 Sliding-Window Local GQA layers per 1 Global K=V Shared GQA layer, with learned per-head **Attention Sinks**, QK-RMSNorm, and native SDPA (`enable_gqa=True`), keeping local KV cache strictly bounded at `O(W + slack)`.
- **Unified 3D M-RoPE + Proportional RoPE (p-RoPE) + YaRN** — Single interleaved rotary module handling 1D text, dynamic aspect-ratio images, multi-frame video, and audio (collapsing identically to 1D RoPE for text), with a 25% rotated / 75% NoPE tail on global layers and NTK-by-parts YaRN context scaling.
- **Block-Level Attention Residuals (AttnRes)** — Scale-consistent depth-wise learned attention over block representations (`embed_norm` + sandwich RMSNorm powered by fused `F.rms_norm`).
- **Vectorized Fused-3D Sparse MoE** — Experts stored in two contiguous 3D tensors (`w_gate_up`, `w_down`) with auto `torch._grouped_mm` on CUDA (AMP `bf16`/`fp16`-safe), **DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias Balancing** (`all_reduce`-synced across DDP/FSDP ranks), properly normalized top-1 Switch aux loss (`== 1.0` at uniform), and Router Z-Loss.
- **Native Multimodal Stems** — Zero-dependency `DynamicVisionStem` (16×16 patch + 2×2 spatial merger, intra-image bidirectional attention, video temporal pooling) and differentiable `NativeAudioStem` (Log-Mel spectrogram + Conv1D, amplitude/phase invariant) spliced per-sample with 3D `(t, h, w)` coordinates.
- **Multi-Step Unrolled MTP Drafter** — Built-in Multi-Token Prediction module (with `TrainedClusteredVocabHead` and `cluster_routing_loss`) powering exact greedy & stochastic **Speculative Decoding** (`SpeculativeDecoder`) with lossless `HybridKVCache.crop()` rollback.
- **Native Reasoning Stack** — Structured `<|think_start|> ... <|think_end|>` control tokens, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), Process Value & Confidence heads, and a batched **GRPO / Dr. GRPO / DAPO** RLVR trainer.

#### Production Stack

| Subsystem | Module | Key Capabilities |
|---|---|---|
| **Tokenizer-Agnostic Bridge** | `farai.tokenizer` | Bring ANY tokenizer: Hugging Face `AutoTokenizer`, `tiktoken`, `sentencepiece`, custom callables, or zero-dep `ByteLevelFallbackTokenizer`. Includes `bind_special_tokens(tok, cfg)`, `resize_token_embeddings()`, and `format_sft_conversation()`. |
| **Data Pipeline & Packing** | `farai.data` | Zero-copy memmap `.bin`/`.npy`, `.jsonl`/`.jsonl.gz`, `.parquet` (map-style & sharded streaming), First-Fit & Stream **Sequence Packing** with exact block-diagonal `document_ids` attention isolation, per-document RoPE reset, and cross-document MTP masking. |
| **Multi-GPU DDP & FSDP2/FSDP1** | `farai.training.distributed` | `torchrun`-ready `init_distributed()`, DDP with automatic `no_sync()` on grad-accum micro-batches, PyTorch **FSDP2 (`fully_shard`)** + FSDP1 fallback, distributed MoE `expert_bias` `all_reduce`, and rank-0 safe DCP checkpointing. |
| **Auto `float16` `GradScaler`** | `farai.training.trainer` | Automatic `torch.amp.GradScaler` for `use_amp=True` + `float16` (protects Colab T4 / V100) with unscale-before-clip, overflow skip detection, WSD/Cosine/Linear/Constant LR schedules, auto-fused CUDA AdamW, `ModelEMA`, and rotating checkpoints. |
| **Evaluation & Logging** | `farai.evaluation`, `farai.training.logging` | Token-weighted Perplexity, BPB, Top-1 accuracy (all-reduced), `MultipleChoiceTask`, `GenerativeReasoningTask`, `LongContextPPLTask`, `FaraiLMEvalAdapter` (`lm-evaluation-harness`), plus Console, JSONL, TensorBoard (`tb_dir`), and WandB loggers. |
| **Safetensors & HF Ecosystem** | `farai.io`, `farai.hf_compat` | Single & multi-shard `.safetensors` (tied-weight dedup + `model.safetensors.index.json`), `FaraiHFForCausalLM` compatible with `transformers` **v4 & v5**, `FaraiHFCache`, `AutoModelForCausalLM`, and `export_hf_remote_code()`. |
| **Native PEFT (LoRA / DoRA / 3D MoE-LoRA)** | `farai.peft` | Zero-dependency LoRA, **DoRA**, **rsLoRA**, and native **3D MoE Expert LoRA** (`LoRAMoEAdapter`, AMP `fp16`-safe) directly on fused `w_gate_up`/`w_down`, with lossless `merge_lora()` / `unmerge_lora()` and `.safetensors` adapter IO. |
| **`torch.compile` & Static KV Cache** | `farai.compile`, `farai.modules.cache` | Compile-clean branchless masks & losses, per-layer or full-model `compile_model()`, and fixed-shape `StaticHybridKVCache` for CUDA Graphs / `reduce-overhead` decode. |
| **Quantization & Streaming** | `farai.quantization`, `farai.generation.streaming` | Zero-dependency INT8 per-channel & INT4 group-wise weight-only quantization (`QuantizedLinear` + `QuantizedSparseMoE`), plus `generate_stream()` (`StreamEvent` with live `thinking`/`answer`/`tool` phases) and `FaraiEngine`. |

---

### 📊 Verified Model Presets & Benchmarks

Exact parameter counts verified against instantiated models via `python scripts/benchmark.py`:

| Preset | Total Params | Active / Tok | Embeddings | MoE Total | BF16 Weights | BF16 + AdamW |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 6.2M | 2.1M | 0.8M | 3.3M | 12 MB | 95 MB |
| `small` | 21.6M | 6.6M | 2.1M | 14.2M | 41 MB | 330 MB |
| `base_3b` | 3.42B | 678.4M | 201.3M | 2.89B | 6.4 GB | 51.0 GB |
| `farai_32b_a4b` | 32.61B | 3.96B | 805.3M | 29.91B | 60.7 GB | 485.9 GB |
| `farai_120b_a12b` | 121.31B | 11.41B | 1.34B | 114.57B | 226.0 GB | 1807.6 GB |

**Measured Highlights:**

| Benchmark | Setup | Verified Result |
|---|---|---|
| **Fused-3D Sparse MoE** | 128 experts, top-8, dim=512, CPU 4-thread | Decode 1 tok: **`2.66 ms`** · Prefill 512 tok: **`73.97 ms`** (auto uses `torch._grouped_mm` on CUDA `bf16`/`fp16`) |
| **Bounded 5:1 Hybrid KV Cache** | window=32, 160 tok | **`1.62×`** smaller in FP32 · **`4.05×`** smaller with INT8 global KV (`158.6 KB` vs `642.8 KB`) |
| **Sequence Packing** | First-Fit + `document_ids` | Token utilization **`21.2% → 96.2%`** (**`4.55×`** fewer forward slots), `< 1e-4` cross-document leakage |
| **Zero-Dep INT8 Quantization** | `tiny` FP32 → INT8 | **`2.16×`** smaller · `mean \|Δlogit\| = 0.0082` · **`100%`** top-1 agreement |
| **Zero-Dep INT4 Quantization** | `tiny` FP32 → INT4 | **`2.62×`** smaller · `mean \|Δlogit\| = 0.0713` · **`100%`** top-1 agreement |
| **Automated Verification** | Colab T4, Python 3.13 | **`29 / 29` pytest passed** (`17` core invariants + `12` production incl. 2-process DDP) · **`9 / 9`** `demo_end_to_end.py` stages (`Safetensors round-trip max \|Δlogit\| = 0.00e+00`, `Speculative decode exact_match = True`) |

---

### 🚀 Installation & Quick Start

```bash
git clone https://github.com/mrfdl7373773-max/farai-architecture.git
cd farai-architecture

# Minimal core (torch + numpy only, 100% tokenizer-agnostic)
pip install -e .

# Full production extras (safetensors, transformers, pyarrow, tensorboard, wandb, pytest)
pip install -e ".[all]"
```

#### 1. Plug In Any Tokenizer

```python
from farai import FaraiConfig, FaraiForCausalLM, bind_special_tokens, ByteLevelFallbackTokenizer

# Bring ANY tokenizer: Hugging Face AutoTokenizer, tiktoken, SentencePiece, or ByteLevelFallbackTokenizer
tok = ByteLevelFallbackTokenizer()

cfg = FaraiConfig.tiny()
bind_special_tokens(tok, cfg)  # Aligns vocab_size & structured control token IDs
model = FaraiForCausalLM(cfg)
```

#### 2. End-to-End CLI Pipeline

```bash
# Step 1: Tokenize JSONL / JSONL.GZ / Parquet / plain text into zero-copy .bin shards
python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# Step 2a: Single GPU / Colab T4 float16 (auto GradScaler) + LoRA + 3D MoE Expert LoRA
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

# Step 2b: Multi-GPU FSDP2 pretraining with WSD schedule & torch.compile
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

# Step 3: Evaluate Perplexity / BPB / Top-1 Accuracy
python scripts/evaluate.py --model runs/base_3b/final_model --data data/shards/val.bin --tokenizer byte

# Step 4: Stream generation (effort: off | low | medium | high)
python scripts/generate.py --model runs/base_3b/final_model --tokenizer byte \
    --prompt "Explain sparse MoE:" --effort off --stream --quantize int4

# Step 5: Export to Hugging Face Hub format (sharded .safetensors + trust_remote_code=True)
python scripts/export_hf.py --model runs/base_3b/final_model --output-dir exported_hf/farai-3b --max-shard-size 4GB
```

#### 3. Native PEFT & Hugging Face Compatibility

```python
from farai import LoraConfig, apply_lora, merge_lora, save_lora_adapter
from farai.hf_compat import FaraiHFForCausalLM, export_hf_remote_code

apply_lora(model, LoraConfig(r=16, alpha=32.0, use_dora=True, adapt_moe_experts=True))
# ... train with FaraiTrainer ...
save_lora_adapter(model, "checkpoints/my_lora")
merge_lora(model)  # Lossless merge into base + 3D MoE weights

hf_model = FaraiHFForCausalLM.from_farai(model)
out = hf_model.generate(input_ids, max_new_tokens=64, do_sample=True, top_p=0.9)

export_hf_remote_code(model, "exported_hf/farai", max_shard_size="4GB")
```

#### 4. Tests & Benchmarks

```bash
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

---

### 📂 Repository Layout

&lt;details&gt;
&lt;summary&gt;&lt;b&gt;Click to expand directory tree&lt;/b&gt;&lt;/summary&gt;

```text
farai-architecture/
├── pyproject.toml                 # Minimal core deps + optional extras
├── LICENSE                        # Apache-2.0
├── CONTRIBUTING.md
├── .github/workflows/ci.yml       # GitHub Actions CI
├── farai/
│   ├── __init__.py                # Public API surface
│   ├── config.py                  # FaraiConfig, presets, JSON/pretrained IO, memory estimator
│   ├── io.py                      # Single & sharded .safetensors + tied-weight dedup
│   ├── losses.py                  # Chunked CE, cluster_routing_loss, GRPO logprobs
│   ├── model.py                   # FaraiDecoderLayer & FaraiForCausalLM
│   ├── tokenizer.py               # Tokenizer-agnostic bridge + SFT formatter + byte fallback
│   ├── compile.py                 # torch.compile integration
│   ├── hf_compat.py               # HF PreTrainedModel (v4 & v5) + FaraiHFCache + Hub export
│   ├── quantization.py            # Zero-dep INT8 / INT4 weight-only quantization
│   ├── data/                      # Memmap .bin, JSONL, Parquet, Streaming, Packing & Collators
│   ├── peft/                      # LoRA, DoRA, rsLoRA & 3D MoE Expert LoRA
│   ├── evaluation/                # Distributed PPL/BPB, Eval Harness & lm-eval adapter
│   ├── generation/                # ThinkingBudgetController, SpeculativeDecoder, Streaming & FaraiEngine
│   ├── modules/                   # Norm, 3D M-RoPE/YaRN, AttnRes, KV Cache, Attention, MoE, MM, MTP, Reasoning
│   └── training/                  # Distributed (DDP/FSDP2/FSDP1), Loggers, FaraiTrainer, GRPOTrainer
├── scripts/                       # prepare_data, train, evaluate, generate, export_hf, benchmark, demo_end_to_end
└── tests/                         # test_farai.py (17) & test_farai_production.py (12)
```

&lt;/details&gt;

---

&lt;a id=&quot;bahasa-indonesia&quot;&gt;&lt;/a&gt;

## 🇮🇩 Bahasa Indonesia

**Farai** (`FaraiForCausalLM`, `v1.0.0`) adalah framework dan arsitektur LLM *open-source* berbasis PyTorch murni untuk kebutuhan riset, eksperimen, hingga training skala besar — mulai dari **Google Colab T4** gratis sampai cluster multi-GPU **FSDP2**.

> [!NOTE]
> **Ringan & Bebas Tokenizer:** Dependensi intinya sangat minimal (`torch>=2.5.0` + `numpy>=1.24.0`), dan **tidak mengunci kamu pada satu tokenizer**. Gunakan Hugging Face `AutoTokenizer`, `tiktoken`, SentencePiece, fungsi *callable* custom, atau `ByteLevelFallbackTokenizer` bawaan.

### ✨ Fitur Utama

- **Arsitektur Modern & Lengkap** — Hybrid Attention **5:1** (5 Sliding-Window Local GQA + 1 Global K=V Shared GQA dengan *Attention Sinks* dan QK-RMSNorm), **3D M-RoPE + p-RoPE + YaRN**, **Block AttnRes**, dan **Vectorized Fused-3D Sparse MoE** dengan *aux-loss-free balancing* ala DeepSeek-V3 serta `Router Z-Loss`.
- **Multimodal & Reasoning Bawaan** — `DynamicVisionStem` (gambar/video tanpa ViT eksternal) + `NativeAudioStem` (Log-Mel + Conv1D), **Multi-Step MTP** untuk *Speculative Decoding* eksak, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), serta trainer **GRPO / Dr. GRPO / DAPO**.
- **Siap Colab T4 & Multi-GPU** — `FaraiTrainer` otomatis mengaktifkan `GradScaler` saat memakai `--dtype fp16` (teruji *live* di Colab T4), mendukung DDP/FSDP2/FSDP1, `torch.compile`, `ModelEMA`, jadwal LR WSD/Cosine, serta logger Console, JSONL, TensorBoard (`--tb-dir`), dan WandB.
- **Native PEFT & Kuantisasi Tanpa Dependensi** — LoRA, **DoRA**, **rsLoRA**, dan **3D MoE Expert LoRA** langsung pada tensor 3D `w_gate_up`/`w_down`, plus kuantisasi *weight-only* INT8 & INT4 bawaan.
- **Ekosistem Hugging Face & Safetensors** — Ekspor `.safetensors` tunggal maupun multi-shard (`model.safetensors.index.json`), serta `FaraiHFForCausalLM` yang kompatibel dengan `transformers` **v4 & v5**.
- **Teruji Penuh** — **`29 / 29` pytest lulus** di Colab T4 (termasuk DDP 2-proses asli) dan **`9 / 9` tahap** `scripts/demo_end_to_end.py` lulus (`safetensors round-trip max |Δlogit| = 0.00e+00`, kompresi INT8 **`2.16×`**).

### ⚡ Mulai Cepat (Google Colab T4)

```python
!git clone https://github.com/mrfdl7373773-max/farai-architecture.git
%cd farai-architecture
!pip install -q -e ".[safetensors,data]"

# 1. Ubah teks (.txt / .jsonl / .parquet) menjadi shard binary .bin
!python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# 2. Latih preset tiny (~6.2M total / ~2.1M aktif) dengan fp16 di Colab T4
!python scripts/train.py \
    --preset tiny \
    --train-data data/shards/train.bin \
    --val-data data/shards/val.bin \
    --tokenizer byte \
    --seq-len 256 \
    --batch-size 16 \
    --grad-accum 2 \
    --max-steps 1000 \
    --dtype fp16 \
    --eval-every 500 \
    --save-every 500 \
    --output-dir runs/farai_tiny

# 3. Coba generasi teks streaming
!python scripts/generate.py \
    --model runs/farai_tiny/final_model \
    --tokenizer byte \
    --prompt "Indonesia adalah sebuah negara" \
    --max-new-tokens 256 \
    --temperature 0.7 \
    --top-p 0.9 \
    --repetition-penalty 1.1 \
    --stream
```

### 📌 Preset Model

| Preset | Total Param | Aktif / Token | Bobot BF16 | BF16 + AdamW | Cocok Untuk |
|---|---:|---:|---:|---:|---|
| `tiny` | 6.2M | 2.1M | 12 MB | 95 MB | Unit test, CI, eksperimen cepat di CPU / Colab T4 |
| `small` | 21.6M | 6.6M | 41 MB | 330 MB | Ablasi & eksperimen LLM kecil di GPU tunggal |
| `base_3b` | 3.42B | 678.4M | 6.4 GB | 51.0 GB | Pretraining skala menengah (multi-GPU / FSDP2) |
| `farai_32b_a4b` | 32.61B | 3.96B | 60.7 GB | 485.9 GB | Model Sparse-MoE kelas menengah-besar (~8× sparsity) |
| `farai_120b_a12b` | 121.31B | 11.41B | 226.0 GB | 1807.6 GB | Skala frontier cluster multi-node |

### 🧪 Menjalankan Test & Benchmark

```bash
pip install -e ".[dev,safetensors]"
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

---

## 🤝 Contributing / Kontribusi

Contributions, issues, and feature requests are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

*Kontribusi, laporan bug, dan permintaan fitur sangat terbuka. Silakan baca [CONTRIBUTING.md](CONTRIBUTING.md) sebelum mengirim pull request.*

## 📄 License / Lisensi

Licensed under the **Apache License 2.0** — see [LICENSE](https://www.google.com/search?q=LICENSE) for details.

&lt;div align=&quot;center&quot;&gt;
  &lt;sub&gt;Built with pure PyTorch for open research &amp; scalable training.&lt;/sub&gt;
&lt;/div&gt;
