

[CI](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fmrfdl7373773-max%2Ffarai-architecture%2Factions)



[License: Apache 2.0](https://www.google.com/search?q=LICENSE)

[English](README.md) | **Bahasa Indonesia**

---

## Ringkasan

**Farai** (`FaraiForCausalLM`, `v1.0.0`) adalah framework LLM *open-source* menyeluruh untuk kebutuhan riset, eksperimen, hingga pretraining skala besar — berjalan mulus dari satu GPU **Google Colab T4** hingga cluster multi-GPU **FSDP2**.

- **Dependensi inti sangat ringan**: cukup `torch>=2.5.0` dan `numpy>=1.24.0`.
- **Bebas tokenizer (*tokenizer-agnostic*)**: bebas memakai Hugging Face `AutoTokenizer`, `tiktoken`, `SentencePiece`, callable custom, atau `ByteLevelFallbackTokenizer` bawaan tanpa dependensi tambahan.
- **Siklus produksi lengkap**: tokenisasi & *sequence packing*, pretraining (DDP/FSDP2/FSDP1 + auto `float16` `GradScaler`), PEFT (`LoRA`/`DoRA`/`rsLoRA`/`3D MoE-LoRA`), RLVR (`GRPO`/`Dr. GRPO`/`DAPO`), evaluasi, kuantisasi (`INT8`/`INT4`), *speculative decoding*, *streaming*, dan ekspor ke Hugging Face Hub.

---

## Arsitektur



### Komponen Inti

- **Hybrid Attention 5:1** — Lima layer Sliding-Window Local GQA per satu layer Global K=V Shared GQA (layer terakhir selalu global) dengan *learned attention sinks*, QK-RMSNorm, non-affine V-Norm, dan SDPA native `enable_gqa=True`.
- **3D M-RoPE + p-RoPE + YaRN** — Satu modul rotari untuk teks 1D (identik dengan 1D RoPE), gambar multi-rasio, video, dan audio, dengan 25% rotated / 75% NoPE tail pada layer global.
- **Vectorized Fused-3D Sparse MoE** — Semua expert disimpan dalam dua tensor 3D kontigu (`w_gate_up`, `w_down`) memakai `torch._grouped_mm` di CUDA (aman AMP `bf16`/`fp16`), *aux-loss-free dynamic bias balancing* ala DeepSeek-V3 (`all_reduce`-synced lintas rank), Switch aux loss top-1 ternormalisasi (`1.0` saat seragam), dan Router Z-Loss.
- **Stem Multimodal Native** — `DynamicVisionStem` (patch 16×16 + merger spasial 2×2, atensi dua arah intra-gambar) dan `NativeAudioStem` (Log-Mel + Conv1D) tanpa ViT encoder eksternal.
- **Multi-Step MTP & Stack Reasoning** — Drafter Multi-Token Prediction untuk *speculative decoding* eksak (greedy/stokastik) dengan rollback `HybridKVCache.crop()`, token kontrol `<|think_start|> ... <|think_end|>`, `ThinkingBudgetController` (`off` / `low` / `medium` / `high`), dan `GRPOTrainer` (Dr. GRPO / DAPO).

### Stack Produksi

| Subsistem | Modul | Kemampuan Utama |
|---|---|---|
| **Bridge Tokenizer** | `farai.tokenizer` | `AutoTokenizer`, `tiktoken`, `SentencePiece`, custom callable, `ByteLevelFallbackTokenizer`, `bind_special_tokens(tok, cfg)`, `format_sft_conversation()` |
| **Data & Packing** | `farai.data` | Memmap `.bin`/`.npy`, `.jsonl`/`.jsonl.gz`, `.parquet`, streaming, First-Fit Sequence Packing dengan isolasi `document_ids` dan reset RoPE |
| **Training & Distribusi** | `farai.training` | `FaraiTrainer` (auto `float16` `GradScaler`, LR WSD/Cosine, `ModelEMA`, checkpoint bergilir), DDP/`no_sync()`, FSDP2/FSDP1, `GRPOTrainer` |
| **Logging & Evaluasi** | `farai.evaluation`, `farai.training.logging` | Perplexity/BPB/Akurasi terdistribusi, `FaraiLMEvalAdapter` (`lm-evaluation-harness`), Console, JSONL, TensorBoard (`tb_dir`), WandB |
| **PEFT & Kuantisasi** | `farai.peft`, `farai.quantization` | LoRA, DoRA, rsLoRA, 3D MoE Expert LoRA aman AMP `fp16` (`merge_lora()`/`unmerge_lora()`), kuantisasi *weight-only* INT8/INT4 |
| **Serving & HF Hub** | `farai.io`, `farai.hf_compat`, `farai.generation` | Sharded `.safetensors`, `transformers` v4/v5 `PreTrainedModel` + `FaraiHFCache`, `StaticHybridKVCache`, `torch.compile`, `generate_stream()` |

---

## Preset Model & Benchmark

Jumlah parameter eksak diverifikasi lewat `python scripts/benchmark.py`:

| Preset | Total Param | Aktif / Token | Embedding | Total MoE | Bobot BF16 | BF16 + AdamW |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 6.2M | 2.1M | 0.8M | 3.3M | 12 MB | 95 MB |
| `small` | 21.6M | 6.6M | 2.1M | 14.2M | 41 MB | 330 MB |
| `base_3b` | 3.42B | 678.4M | 201.3M | 2.89B | 6.4 GB | 51.0 GB |
| `farai_32b_a4b` | 32.61B | 3.96B | 805.3M | 29.91B | 60.7 GB | 485.9 GB |
| `farai_120b_a12b` | 121.31B | 11.41B | 1.34B | 114.57B | 226.0 GB | 1807.6 GB |

**Hasil Pengujian:**

- **Fused-3D Sparse MoE** (128E, top-8, dim=512, CPU 4-thread): decode 1 token `2.66 ms` · prefill 512 token `73.97 ms` (otomatis memakai `torch._grouped_mm` di CUDA `bf16`/`fp16`).
- **Hybrid KV Cache 5:1** (window=32, 160 tok): **1.62×** lebih hemat (FP32) · **4.05×** lebih hemat dengan global KV INT8 (`158.6 KB` vs `642.8 KB`).
- **Sequence Packing** (First-Fit + `document_ids`): utilisasi token naik dari **21.2% → 96.2%** (**4.55×** lebih efisien) dengan kebocoran antar-dokumen `< 1e-4`.
- **Kuantisasi INT8 / INT4** (`tiny`): **2.16×** lebih kecil di INT8 (`mean |Δlogit| = 0.0082`, `100%` top-1) · **2.62×** lebih kecil di INT4 (`mean |Δlogit| = 0.0713`, `100%` top-1).
- **Verifikasi End-to-End** (Colab T4, Python 3.13): **29 / 29 pytest lulus** (termasuk DDP 2-proses asli) · **9 / 9 tahap** `demo_end_to_end.py` lulus (`safetensors max |Δlogit| = 0.00e+00`, `speculative exact_match = True`).

---

## Instalasi

```bash
git clone https://github.com/mrfdl7373773-max/farai-architecture.git
cd farai-architecture

# Core minimal (torch + numpy saja)
pip install -e .

# Semua fitur produksi (safetensors, transformers, pyarrow, tensorboard, wandb, pytest)
pip install -e ".[all]"
```

---

## Mulai Cepat (Google Colab T4)

```python
!git clone https://github.com/mrfdl7373773-max/farai-architecture.git
%cd farai-architecture
!pip install -q -e ".[safetensors,data]"

# 1. Tokenisasi korpus (.txt / .jsonl / .parquet) menjadi shard binary .bin
!python scripts/prepare_data.py \
    --input data/corpus.jsonl \
    --output-dir data/shards \
    --tokenizer byte

# 2. Latih preset tiny dengan auto fp16 GradScaler di Colab T4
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

# 3. Generasi teks streaming (effort: off | low | medium | high)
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

### Menjalankan Test & Benchmark

```bash
pytest -v
python scripts/benchmark.py
python scripts/demo_end_to_end.py
```

---

## Struktur Proyek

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

## Kontribusi & Lisensi

Kontribusi sangat terbuka — silakan baca [CONTRIBUTING.md](CONTRIBUTING.md).
Berlisensi **Apache License 2.0** — lihat [LICENSE](https://www.google.com/search?q=LICENSE).
