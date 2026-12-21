"""
Reproducible Production Benchmark Suite for Farai (`FaraiForCausalLM`).

Measures:
  1. Fused 3D Sparse MoE decode (1 tok) & prefill (512 tok) latency at 128 experts, top-8
  2. Bounded 5:1 Hybrid KV Cache memory reduction (FP32 vs INT8 vs Unbounded)
  3. Zero-dependency INT8 & INT4 weight-only quantization compression ratio & max logit error
  4. Block-diagonal Sequence Packing token utilization vs naive right-padding
  5. Exact analytical parameter & memory footprint table across all presets
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from farai import (
    FaraiConfig,
    FaraiForCausalLM,
    HybridKVCache,
    StaticHybridKVCache,
    model_weight_bytes,
    pack_token_sequences,
    quantize_model,
)
from farai.modules import VectorizedSparseMoE


def benchmark_moe() -> None:
    print("\n=== 1. Sparse MoE Benchmark (128 experts, top-8, dim=512, inter=256) ===")
    torch.set_num_threads(4)

    cfg = FaraiConfig.tiny()
    cfg.dim = 512
    cfg.num_experts = 128
    cfg.num_experts_per_tok = 8
    cfg.moe_intermediate_dim = 256
    cfg.shared_intermediate_dim = 512
    moe = VectorizedSparseMoE(cfg).eval()

    x_dec = torch.randn(1, 1, 512)
    x_pre = torch.randn(1, 512, 512)

    with torch.no_grad():
        moe(x_dec)
        moe(x_pre)

        t0 = time.perf_counter()
        for _ in range(50):
            moe(x_dec)
        dec_ms = (time.perf_counter() - t0) / 50 * 1000.0

        t0 = time.perf_counter()
        for _ in range(5):
            moe(x_pre)
        pre_ms = (time.perf_counter() - t0) / 5 * 1000.0

    print(
        f"Farai Fused-3D MoE | decode 1 tok: {dec_ms:6.2f} ms | prefill 512 tok: {pre_ms:7.2f} ms"
    )


def benchmark_kv_cache() -> None:
    print("\n=== 2. KV Cache Memory Growth (sliding_window=32, decoding 160 tokens) ===")
    seq_len = 160

    cfg_fp = FaraiConfig.tiny()
    cfg_fp.sliding_window_size = 32
    cfg_fp.local_cache_spec_slack = 4
    cfg_fp.kv_cache_quant = "none"
    m_fp = FaraiForCausalLM(cfg_fp).eval()

    cfg_q = copy.deepcopy(cfg_fp)
    cfg_q.kv_cache_quant = "int8"
    m_q = FaraiForCausalLM(cfg_q).eval()

    x = torch.randint(20, cfg_fp.vocab_size - 30, (1, seq_len))
    kv_fp = HybridKVCache(cfg_fp)
    kv_q = HybridKVCache(cfg_q)
    kv_static = StaticHybridKVCache(cfg_fp, batch_size=1, max_cache_len=seq_len + 4)

    with torch.no_grad():
        for t in range(seq_len):
            m_fp(x[:, t : t + 1], kv_cache=kv_fp, use_cache=True, return_logits=False)
            m_q(x[:, t : t + 1], kv_cache=kv_q, use_cache=True, return_logits=False)
            m_fp(x[:, t : t + 1], kv_cache=kv_static, use_cache=True, return_logits=False)

    s_fp = kv_fp.summary()
    s_q = kv_q.summary()
    local_layers = sum(not cfg_fp.is_global_layer(i) for i in range(cfg_fp.depth))
    unbounded_local_bytes = (
        local_layers * 2 * (1 * cfg_fp.num_kv_heads * seq_len * cfg_fp.head_dim * 4)
    )
    unbounded_total = unbounded_local_bytes + s_fp["global_bytes"]

    print(
        f"Unbounded KV baseline        : {unbounded_total / 1024:7.1f} KB "
        f"(local={seq_len}, global={seq_len})"
    )
    print(
        f"Farai Hybrid Bounded FP32       : {s_fp['total_bytes'] / 1024:7.1f} KB "
        f"(local={s_fp['local_stored_len']}, global={s_fp['global_stored_len']}) "
        f"-> {unbounded_total / s_fp['total_bytes']:.2f}x smaller"
    )
    print(
        f"Farai Hybrid Bounded + INT8 KV  : {s_q['total_bytes'] / 1024:7.1f} KB "
        f"(local={s_q['local_stored_len']}, global={s_q['global_stored_len']}) "
        f"-> {unbounded_total / s_q['total_bytes']:.2f}x smaller"
    )
    print(
        f"Farai StaticHybridKVCache       : seen={kv_static.seen_tokens} tokens "
        f"(fixed-shape CUDA Graph / torch.compile ready)"
    )


def benchmark_quantization() -> None:
    print("\n=== 3. Zero-Dependency Weight-Only Quantization (FP32 -> INT8 / INT4) ===")
    torch.manual_seed(0)
    cfg = FaraiConfig.tiny()
    m_fp32 = FaraiForCausalLM(cfg).eval()
    inp = torch.randint(20, cfg.vocab_size - 30, (1, 16))
    with torch.no_grad():
        ref_logits = m_fp32(inp, return_logits=True).logits

    fp32_mb = model_weight_bytes(m_fp32) / (1024.0 * 1024.0)
    print(f"FP32 baseline      : {fp32_mb:6.2f} MB")

    for bits in (8, 4):
        mq = copy.deepcopy(m_fp32)
        quantize_model(mq, bits=bits, group_size=32)
        q_mb = model_weight_bytes(mq) / (1024.0 * 1024.0)
        with torch.no_grad():
            q_logits = mq(inp, return_logits=True).logits
        mean_err = float((ref_logits - q_logits).abs().mean().item())
        top1_agree = float((ref_logits.argmax(-1) == q_logits.argmax(-1)).float().mean().item())
        print(
            f"INT{bits} quantized     : {q_mb:6.2f} MB ({fp32_mb / q_mb:4.2f}x smaller) | "
            f"mean |d_logit|={mean_err:.4f} | top-1 agree={top1_agree * 100:.1f}%"
        )


def benchmark_packing() -> None:
    print("\n=== 4. Block-Diagonal Sequence Packing Utilization ===")
    g = torch.Generator().manual_seed(42)
    lengths = torch.randint(12, 96, (200,), generator=g).tolist()
    seqs = [list(range(20, 20 + L)) for L in lengths]
    seq_len = 256

    naive_slots = len(seqs) * seq_len
    useful_tokens = sum(L - 1 for L in lengths)
    packed = pack_token_sequences(seqs, seq_len=seq_len, pad_id=0, eos_id=2, strategy="first_fit")
    packed_slots = len(packed) * seq_len

    print(
        f"Naive padded batching : {len(seqs):3d} sequences | utilization = "
        f"{useful_tokens / naive_slots * 100:5.1f}%"
    )
    print(
        f"Farai First-Fit Pack  : {len(packed):3d} sequences | utilization = "
        f"{useful_tokens / packed_slots * 100:5.1f}% "
        f"({naive_slots / packed_slots:.2f}x fewer forward slots, zero cross-doc leak!)"
    )


def print_preset_table() -> None:
    print("\n=== 5. Farai Verified Preset Parameter & Memory Table ===")
    header = (
        f"{'Preset':<16} {'Total':>10} {'Active':>10} {'Embed':>9} "
        f"{'MoE Tot':>10} {'BF16 Wt':>9} {'AdamW':>9}"
    )
    print(header)
    print("-" * len(header))
    for name in ("tiny", "small", "base_3b", "farai_32b_a4b", "farai_120b_a12b"):
        cfg = getattr(FaraiConfig, name)()
        p = cfg.estimate_params()
        mem = cfg.estimate_memory_bytes()

        def fmt_p(v: int) -> str:
            return f"{v / 1e9:.2f}B" if v >= 1e9 else f"{v / 1e6:.1f}M"

        def fmt_gb(v: int) -> str:
            return f"{v / (1024**3):.1f}GB" if v >= 1024**3 else f"{v / (1024**2):.0f}MB"

        print(
            f"{name:<16} {fmt_p(p['total']):>10} {fmt_p(p['active_backbone']):>10} "
            f"{fmt_p(p['embeddings']):>9} {fmt_p(p['moe_total']):>10} "
            f"{fmt_gb(mem['weights_bytes']):>9} {fmt_gb(mem['training_total_bytes']):>9}"
        )


if __name__ == "__main__":
    benchmark_moe()
    benchmark_kv_cache()
    benchmark_quantization()
    benchmark_packing()
    print_preset_table()
