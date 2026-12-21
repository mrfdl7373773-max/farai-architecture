&lt;h1 align=&quot;center&quot;&gt;Farai&lt;/h1&gt;

&lt;h3 align=&quot;center&quot;&gt;A modular, tokenizer-agnostic, multimodal and reasoning Sparse-MoE Transformer in pure PyTorch.&lt;br&gt;Built to train from a free Colab T4 up to multi-GPU FSDP2 clusters.&lt;/h3&gt;

&lt;p align=&quot;center&quot;&gt;
  &lt;a href=&quot;https://github.com/mrfdl7373773-max/farai-architecture/actions&quot;&gt;&lt;img alt=&quot;CI&quot; src=&quot;https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white&quot;&gt;&lt;/a&gt;
  &lt;img alt=&quot;Version&quot; src=&quot;https://img.shields.io/badge/Version-v1.0.0-6E40C9?style=flat-square&quot;&gt;
  &lt;img alt=&quot;Python 3.10+&quot; src=&quot;https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white&quot;&gt;
  &lt;img alt=&quot;PyTorch 2.5+&quot; src=&quot;https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white&quot;&gt;
  &lt;img alt=&quot;Tests&quot; src=&quot;https://img.shields.io/badge/Tests-29%20passed-2ea44f?style=flat-square&quot;&gt;
  &lt;a href=&quot;LICENSE&quot;&gt;&lt;img alt=&quot;License Apache 2.0&quot; src=&quot;https://img.shields.io/badge/License-Apache%202.0-0969DA?style=flat-square&quot;&gt;&lt;/a&gt;
&lt;/p&gt;

&lt;p align=&quot;center&quot;&gt;
  &lt;a href=&quot;#install&quot;&gt;Install&lt;/a&gt; 路
  &lt;a href=&quot;#quick-start&quot;&gt;Quick start&lt;/a&gt; 路
  &lt;a href=&quot;#benchmarks&quot;&gt;Benchmarks&lt;/a&gt; 路
  &lt;a href=&quot;#project-layout&quot;&gt;Layout&lt;/a&gt; 路
  &lt;a href=&quot;#english&quot;&gt;English&lt;/a&gt; 路
  &lt;a href=&quot;#bahasa-indonesia&quot;&gt;Bahasa Indonesia&lt;/a&gt;
&lt;/p&gt;

---

## English

Farai (`FaraiForCausalLM`, `v1.0.0`) is an open-source LLM architecture and training stack written in pure PyTorch. Core dependencies stay intentionally minimal (`torch>=2.5.0` and `numpy>=1.24.0`), and you are never locked into a single tokenizer.

### Install

```bash
git clone https://github.com/mrfdl7373773-max/farai-architecture.git
cd farai-architecture

pip install -e .          # minimal core: torch + numpy only
pip install -e ".[all]"   # safetensors, transformers, pyarrow, tensorboard, wandb, pytest
```

> [!NOTE]
> `FaraiTrainer` automatically enables `torch.amp.GradScaler` when using `--dtype fp16`, so training works safely on Colab T4 and V100 GPUs out of the box.

### Features

- **Hybrid 5:1 attention.** Five sliding-window local GQA layers per global K=V shared GQA layer, with learned attention sinks, QK-RMSNorm, and native SDPA (`enable_gqa=True`). Local KV cache stays bounded at `O(W + slack)`.
- **Unified 3D M-RoPE, p-RoPE, and YaRN.** One rotary module handles 1D text, dynamic aspect-ratio images, video frames, and audio (collapsing identically to 1D RoPE for text), with a 25% rotated / 75% NoPE tail on global layers and NTK-by-parts YaRN scaling.
- **Block-level AttnRes.** Scale-consistent depth-wise learned attention over block representations (`embed_norm` and sandwich RMSNorm powered by fused `F.rms_norm`).
- **Fused-3D Sparse MoE.** Experts stored in two contiguous 3D tensors (`w_gate_up`, `w_down`) with auto `torch._grouped_mm` on CUDA, DeepSeek-V3 auxiliary-loss-free dynamic bias balancing (`all_reduce`-synced across ranks), normalized top-1 Switch aux loss (`== 1.0` at uniform), and Router Z-Loss.
- **Native multimodal stems.** Zero-dependency `DynamicVisionStem` (16脳16 patch + 2脳2 spatial merger, intra-image bidirectional attention, video temporal pooling) and differentiable `NativeAudioStem` (Log-Mel spectrogram + Conv1D), spliced per sample with 3D `(t, h, w)` coordinates.
- **Speculative decoding and reasoning.** Multi-step unrolled MTP drafter (`TrainedClusteredVocabHead` and `cluster_routing_loss`) for exact greedy and stochastic decoding with `HybridKVCache.crop()`, `<|think_start|> ... <|think_end|>` control tokens, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), value and confidence heads, and a batched GRPO / Dr. GRPO / DAPO trainer.
- **Tokenizer-agnostic.** Bring Hugging Face `AutoTokenizer`, `tiktoken`, SentencePiece, a custom callable, or the built-in zero-dep `ByteLevelFallbackTokenizer` with `bind_special_tokens(tok, cfg)`.
- **Production stack included.** Sequence packing with block-diagonal `document_ids` isolation, DDP and FSDP2/FSDP1, `torch.compile`, `StaticHybridKVCache`, WSD/Cosine/Linear/Constant LR schedules, `ModelEMA`, rotating checkpoints, TensorBoard/WandB/JSONL loggers, and `lm-evaluation-harness` integration.
- **Native PEFT, quantization, and HF export.** Zero-dep LoRA, DoRA, rsLoRA, and 3D MoE Expert LoRA (`LoRAMoEAdapter`) directly on `w_gate_up`/`w_down`, INT8/INT4 weight-only quantization, streaming generation (`FaraiEngine`), sharded `.safetensors`, and `FaraiHFForCausalLM` compatible with `transformers` v4 and v5.

### Quick start

Plug in any tokenizer:

```python
from farai import FaraiConfig, FaraiForCausalLM, bind_special_tokens, ByteLevelFallbackTokenizer

tok = ByteLevelFallbackTokenizer()
cfg = FaraiConfig.tiny()
bind_special_tokens(tok, cfg)
model = FaraiForCausalLM(cfg)
```

End-to-end CLI pipeline:

```bash
# 1. Tokenize JSONL / JSONL.GZ / Parquet / plain text into zero-copy .bin shards
python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# 2a. Colab T4 float16 (auto GradScaler) + LoRA + 3D MoE Expert LoRA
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

# 2b. Multi-GPU FSDP2 pretraining with WSD schedule and torch.compile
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

# 3. Evaluate Perplexity / BPB / Top-1 accuracy
python scripts/evaluate.py --model runs/base_3b/final_model --data data/shards/val.bin --tokenizer byte

# 4. Stream generation (effort: off | low | medium | high)
python scripts/generate.py --model runs/base_3b/final_model --tokenizer byte \
    --prompt "Explain sparse MoE:" --effort off --stream --quantize int4

# 5. Export to Hugging Face Hub format (sharded .safetensors + trust_remote_code=True)
python scripts/export_hf.py --model runs/base_3b/final_model --output-dir exported_hf/farai-3b --max-shard-size 4GB
```

Native PEFT and Hugging Face compatibility:

```python
from farai import LoraConfig, apply_lora, merge_lora, save_lora_adapter
from farai.hf_compat import FaraiHFForCausalLM, export_hf_remote_code

apply_lora(model, LoraConfig(r=16, alpha=32.0, use_dora=True, adapt_moe_experts=True))
# train with FaraiTrainer...
save_lora_adapter(model, "checkpoints/my_lora")
merge_lora(model)

hf_model = FaraiHFForCausalLM.from_farai(model)
out = hf_model.generate(input_ids, max_new_tokens=64, do_sample=True, top_p=0.9)

export_hf_remote_code(model, "exported_hf/farai", max_shard_size="4GB")
```

### Model presets

Exact parameter counts verified via `python scripts/benchmark.py`:

| Preset | Total Params | Active / Tok | Embeddings | MoE Total | BF16 Weights | BF16 + AdamW |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 6.2M | 2.1M | 0.8M | 3.3M | 12 MB | 95 MB |
| `small` | 21.6M | 6.6M | 2.1M | 14.2M | 41 MB | 330 MB |
| `base_3b` | 3.42B | 678.4M | 201.3M | 2.89B | 6.4 GB | 51.0 GB |
| `farai_32b_a4b` | 32.61B | 3.96B | 805.3M | 29.91B | 60.7 GB | 485.9 GB |
| `farai_120b_a12b` | 121.31B | 11.41B | 1.34B | 114.57B | 226.0 GB | 1807.6 GB |

### Benchmarks

- **Fused-3D Sparse MoE** (128 experts, top-8, dim=512, CPU 4-thread): decode 1 tok `2.66 ms` 路 prefill 512 tok `73.97 ms` (auto uses `torch._grouped_mm` on CUDA `bf16`/`fp16`).
- **Bounded 5:1 Hybrid KV Cache** (window=32, 160 tok): **1.62脳** smaller in FP32, **4.05脳** smaller with INT8 global KV (`158.6 KB` vs `642.8 KB`).
- **Sequence packing** (First-Fit + `document_ids`): token utilization jumps from **21.2% 鈫� 96.2%** (**4.55脳** fewer forward slots) with `< 1e-4` cross-document leakage.
- **Zero-dep quantization** (`tiny` FP32 鈫� INT8 / INT4): **2.16脳** smaller in INT8 (`mean |螖logit| = 0.0082`, 100% top-1 agreement) and **2.62脳** smaller in INT4 (`mean |螖logit| = 0.0713`, 100% top-1 agreement).
- **Verification** (Colab T4, Python 3.13): **29 / 29 pytest passing** (17 core invariants + 12 production tests incl. 2-process DDP) and **9 / 9** `scripts/demo_end_to_end.py` stages (`safetensors` round-trip `max |螖logit| = 0.00e+00`, speculative decode `exact_match = True`).

### Production modules

| Subsystem | Module | What it provides |
|---|---|---|
| Tokenizer bridge | `farai.tokenizer` | `bind_special_tokens`, `resize_token_embeddings`, `format_sft_conversation`, `ByteLevelFallbackTokenizer` |
| Data & packing | `farai.data` | Memmap `.bin`/`.npy`, `.jsonl`/`.jsonl.gz`, `.parquet`, streaming, First-Fit & Stream packing |
| Distributed | `farai.training.distributed` | `init_distributed()`, DDP (`no_sync()`), FSDP2/FSDP1, MoE `expert_bias` sync, rank-0 DCP |
| Trainer | `farai.training.trainer` | Auto `float16` `GradScaler`, unscale-before-clip, WSD/Cosine/Linear/Constant LR, CUDA AdamW, `ModelEMA` |
| Eval & logging | `farai.evaluation`, `farai.training.logging` | PPL, BPB, Top-1, MCQ, generative reasoning, long-context PPL, `lm-eval` adapter, TensorBoard/WandB/JSONL |
| IO & HF compat | `farai.io`, `farai.hf_compat` | Single & sharded `.safetensors`, `FaraiHFForCausalLM` (v4 & v5), `FaraiHFCache`, `export_hf_remote_code()` |
| Native PEFT | `farai.peft` | LoRA, DoRA, rsLoRA, `LoRAMoEAdapter` on 3D MoE weights, lossless `merge_lora()` / `unmerge_lora()` |
| Compile & cache | `farai.compile`, `farai.modules.cache` | Branchless masks/losses, `compile_model()`, `StaticHybridKVCache` for CUDA Graphs |
| Quant & stream | `farai.quantization`, `farai.generation.streaming` | `QuantizedLinear`, `QuantizedSparseMoE` (INT8/INT4), `generate_stream()`, `FaraiEngine` |

### Tests

```bash
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

### Project layout

```text
farai/
  config.py, io.py, losses.py, model.py, tokenizer.py, compile.py, hf_compat.py, quantization.py
  data/         memmap .bin, JSONL, Parquet, streaming, sequence packing and collators
  peft/         LoRA, DoRA, rsLoRA and 3D MoE Expert LoRA
  evaluation/   distributed PPL/BPB, eval harness and lm-eval adapter
  generation/   ThinkingBudgetController, SpeculativeDecoder, streaming and FaraiEngine
  modules/      norm, 3D M-RoPE/YaRN, AttnRes, KV cache, attention, MoE, multimodal, MTP, reasoning
  training/     distributed (DDP/FSDP2/FSDP1), loggers, FaraiTrainer, GRPOTrainer
scripts/        prepare_data, train, evaluate, generate, export_hf, benchmark, demo_end_to_end
tests/          test_farai.py (17) and test_farai_production.py (12)
```

### License

[Apache 2.0](https://www.google.com/search?q=LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute.

---

## Bahasa Indonesia

Farai (`FaraiForCausalLM`, `v1.0.0`) adalah arsitektur dan stack training LLM open-source berbasis PyTorch murni. Dependensi intinya minimal (`torch>=2.5.0` dan `numpy>=1.24.0`), dan kamu tidak pernah dikunci pada satu tokenizer.

### Pemasangan

```bash
git clone https://github.com/mrfdl7373773-max/farai-architecture.git
cd farai-architecture

pip install -e .          # inti minimal: torch + numpy
pip install -e ".[all]"   # safetensors, transformers, pyarrow, tensorboard, wandb, pytest
```

> [!NOTE]
> `FaraiTrainer` otomatis mengaktifkan `torch.amp.GradScaler` saat memakai `--dtype fp16`, jadi training aman langsung jalan di Colab T4 dan V100.

### Fitur

- **Hybrid 5:1 attention.** Lima layer sliding-window local GQA per satu global K=V shared GQA, lengkap dengan attention sinks, QK-RMSNorm, dan SDPA native (`enable_gqa=True`). KV cache lokal tetap terbatas di `O(W + slack)`.
- **Unified 3D M-RoPE, p-RoPE, dan YaRN.** Satu modul rotasi menangani teks 1D, gambar dengan rasio dinamis, frame video, dan audio (identik dengan 1D RoPE untuk teks), dengan porsi 25% rotated / 75% NoPE pada layer global dan penskalaan konteks YaRN.
- **Block-level AttnRes.** Attention terpelajar antar-blok dengan `embed_norm` dan sandwich RMSNorm berbasis `F.rms_norm`.
- **Fused-3D Sparse MoE.** Expert disimpan dalam dua tensor 3D (`w_gate_up`, `w_down`) dengan `torch._grouped_mm` otomatis di CUDA, penyeimbangan bias dinamis ala DeepSeek-V3 tanpa auxiliary loss (tersinkron `all_reduce`), Switch aux loss ter-normalisasi, dan Router Z-Loss.
- **Multimodal bawaan.** `DynamicVisionStem` (patch 16脳16 + merger spasial 2脳2, temporal pooling video) dan `NativeAudioStem` (Log-Mel + Conv1D) yang disisipkan per sampel dengan koordinat 3D `(t, h, w)`.
- **Speculative decoding dan reasoning.** Multi-step MTP drafter untuk speculative decoding eksak dengan `HybridKVCache.crop()`, token `<|think_start|> ... <|think_end|>`, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), value/confidence heads, dan trainer GRPO / Dr. GRPO / DAPO.
- **Bebas tokenizer.** Pakai Hugging Face `AutoTokenizer`, `tiktoken`, SentencePiece, callable custom, atau `ByteLevelFallbackTokenizer` bawaan lewat `bind_special_tokens(tok, cfg)`.
- **Siap produksi.** Sequence packing dengan isolasi `document_ids`, DDP dan FSDP2/FSDP1, `torch.compile`, `StaticHybridKVCache`, jadwal LR WSD/Cosine, `ModelEMA`, checkpoint berputar, serta logger TensorBoard/WandB/JSONL.
- **PEFT, kuantisasi, dan ekspor HF.** LoRA, DoRA, rsLoRA, dan 3D MoE Expert LoRA langsung pada `w_gate_up`/`w_down`, kuantisasi weight-only INT8/INT4 tanpa dependensi tambahan, streaming (`FaraiEngine`), `.safetensors` multi-shard, dan `FaraiHFForCausalLM` untuk `transformers` v4 & v5.

### Mulai cepat

Contoh cepat di Google Colab T4:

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

### Preset model

| Preset | Total Param | Aktif / Token | Bobot BF16 | BF16 + AdamW | Cocok untuk |
|---|---:|---:|---:|---:|---|
| `tiny` | 6.2M | 2.1M | 12 MB | 95 MB | Unit test, CI, eksperimen cepat di CPU / Colab T4 |
| `small` | 21.6M | 6.6M | 41 MB | 330 MB | Ablasi & eksperimen LLM kecil di GPU tunggal |
| `base_3b` | 3.42B | 678.4M | 6.4 GB | 51.0 GB | Pretraining skala menengah (multi-GPU / FSDP2) |
| `farai_32b_a4b` | 32.61B | 3.96B | 60.7 GB | 485.9 GB | Model Sparse-MoE menengah-besar (~8脳 sparsity) |
| `farai_120b_a12b` | 121.31B | 11.41B | 226.0 GB | 1807.6 GB | Skala frontier cluster multi-node |

### Menjalankan test dan benchmark

Perintahnya sama seperti di bagian English di atas:

```bash
pip install -e ".[dev,safetensors]"
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

**29 / 29 pytest lulus** di Colab T4 (termasuk DDP 2-proses asli) dan **9 / 9 tahap** `scripts/demo_end_to_end.py` lulus (`safetensors round-trip max |螖logit| = 0.00e+00`, kompresi INT8 **2.16脳**).

### Lisensi

[Apache 2.0](https://www.google.com/search?q=LICENSE). Lihat [CONTRIBUTING.md](CONTRIBUTING.md) untuk panduan kontribusi.

---

&lt;p align=&quot;center&quot;&gt;Made by Farrel 路 Dibuat oleh Farrel&lt;/p&gt;
