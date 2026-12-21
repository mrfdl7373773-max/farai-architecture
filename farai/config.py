"""
Configuration, special control token protocol, presets, and exact parameter
accounting for Farai.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Union


@dataclass
class FaraiSpecialTokens:
    """
    Structured control token IDs for native multimodal framing, extended
    reasoning (thinking budget), verification, and agentic tool calling.

    Default IDs sit near the top of a small vocab or can be remapped to match
    any tokenizer. Use `FaraiSpecialTokens.for_vocab(vocab_size)` to place them
    safely at the tail of `vocab_size`.
    """

    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    think_start_id: int = 3
    think_end_id: int = 4
    tool_call_start_id: int = 5
    tool_call_end_id: int = 6
    tool_result_start_id: int = 7
    tool_result_end_id: int = 8
    vision_start_id: int = 9
    vision_end_id: int = 10
    image_pad_id: int = 11
    video_start_id: int = 12
    video_end_id: int = 13
    video_pad_id: int = 14
    audio_start_id: int = 15
    audio_end_id: int = 16
    audio_pad_id: int = 17
    verify_id: int = 18

    @classmethod
    def for_vocab(cls, vocab_size: int) -> "FaraiSpecialTokens":
        """Allocate control tokens at the tail of the vocabulary."""
        if vocab_size < 32:
            raise ValueError(f"vocab_size must be >= 32, got {vocab_size}")
        base = vocab_size - 20
        return cls(
            pad_id=0,
            bos_id=1,
            eos_id=2,
            think_start_id=base + 0,
            think_end_id=base + 1,
            tool_call_start_id=base + 2,
            tool_call_end_id=base + 3,
            tool_result_start_id=base + 4,
            tool_result_end_id=base + 5,
            vision_start_id=base + 6,
            vision_end_id=base + 7,
            image_pad_id=base + 8,
            video_start_id=base + 9,
            video_end_id=base + 10,
            video_pad_id=base + 11,
            audio_start_id=base + 12,
            audio_end_id=base + 13,
            audio_pad_id=base + 14,
            verify_id=base + 15,
        )

    @classmethod
    def token_strings(cls) -> Dict[str, str]:
        """Canonical string names for optional registration on any user tokenizer."""
        return {
            "pad_id": "<|pad|>",
            "bos_id": "<|bos|>",
            "eos_id": "<|eos|>",
            "think_start_id": "<|think_start|>",
            "think_end_id": "<|think_end|>",
            "tool_call_start_id": "<|tool_call_start|>",
            "tool_call_end_id": "<|tool_call_end|>",
            "tool_result_start_id": "<|tool_result_start|>",
            "tool_result_end_id": "<|tool_result_end|>",
            "vision_start_id": "<|vision_start|>",
            "vision_end_id": "<|vision_end|>",
            "image_pad_id": "<|image_pad|>",
            "video_start_id": "<|video_start|>",
            "video_end_id": "<|video_end|>",
            "video_pad_id": "<|video_pad|>",
            "audio_start_id": "<|audio_start|>",
            "audio_end_id": "<|audio_end|>",
            "audio_pad_id": "<|audio_pad|>",
            "verify_id": "<|verify|>",
        }

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FaraiSpecialTokens":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: int(v) for k, v in data.items() if k in valid})


@dataclass
class FaraiConfig:
    # ------------------------------------------------------------------
    # Vocabulary & Embeddings
    # ------------------------------------------------------------------
    vocab_size: int = 262_144
    dim: int = 3072
    tie_word_embeddings: bool = True
    embed_norm: bool = True  # Normalizes initial state h0 for AttnRes scale harmony
    final_logit_softcap: Optional[float] = 30.0
    rms_norm_eps: float = 1e-6
    post_norm_affine: bool = True  # Sandwich post-norm learnable scale
    initializer_range: float = 0.02

    # ------------------------------------------------------------------
    # Backbone Depth & Hybrid Attention (5:1 Local SWA / Global K=V)
    # ------------------------------------------------------------------
    depth: int = 32
    global_layer_every: int = 6  # 5 local : 1 global; final layer is always global
    sliding_window_size: int = 1024

    num_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 192

    num_global_kv_heads: int = 4
    global_head_dim: int = 256
    global_k_eq_v: bool = True
    qk_norm: bool = True
    use_attention_sinks: bool = True  # Learned per-KV-head sink key with zero value

    # ------------------------------------------------------------------
    # Unified 3D Multimodal RoPE (M-RoPE) + Proportional RoPE (p-RoPE) + YaRN
    # ------------------------------------------------------------------
    local_rope_theta: float = 10_000.0
    global_rope_theta: float = 1_000_000.0
    global_partial_rotary_factor: float = 0.25  # 25% rotated (3D M-RoPE), 75% NoPE
    rope_scaling_factor: float = 1.0  # >1.0 activates YaRN-style NTK-by-parts scaling
    rope_original_max_pos: int = 8192

    # ------------------------------------------------------------------
    # Sparse Mixture-of-Experts (Vectorized 3D Fused + Aux-Loss-Free)
    # ------------------------------------------------------------------
    num_experts: int = 128
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    moe_intermediate_dim: int = 768
    shared_intermediate_dim: int = 3072
    ffn_activation: Literal["geglu", "swiglu"] = "geglu"
    norm_topk_prob: bool = True
    router_scoring: Literal["softmax", "sigmoid"] = "sigmoid"  # DeepSeek-V3 style
    use_aux_loss_free_balancing: bool = True
    moe_bias_update_rate: float = 1e-3
    router_aux_loss_coef: float = 1e-3  # Light sequence-level regularizer (top-1 normalized)
    router_z_loss_coef: float = 1e-3

    # ------------------------------------------------------------------
    # Attention Residuals (Moonshot / Kimi Block AttnRes — Scale-Consistent)
    # ------------------------------------------------------------------
    attn_res_mode: Literal["block", "full"] = "block"
    attn_res_num_blocks: int = 8
    attn_res_block_reduce: Literal["mean", "sum"] = "mean"

    # ------------------------------------------------------------------
    # KV Cache & Memory Efficiency
    # ------------------------------------------------------------------
    kv_cache_quant: Literal["none", "int8"] = "none"
    local_cache_spec_slack: int = 16  # Extra tokens retained for lossless spec-decode rollback
    chunked_ce_chunk_size: int = 1024  # Chunk size for memory-safe 262k vocab loss
    gradient_checkpointing: bool = False

    # ------------------------------------------------------------------
    # Multi-Step Unrolled MTP Drafter + Trained Clustered Head
    # ------------------------------------------------------------------
    use_mtp: bool = True
    mtp_num_steps: int = 3  # Multi-step unrolled training depth (predicts t+2..t+1+K)
    mtp_dim: int = 1024
    mtp_depth: int = 4  # 3 local + 1 global
    mtp_num_heads: int = 8
    mtp_num_kv_heads: int = 4
    mtp_head_dim: int = 128
    mtp_intermediate_dim: int = 2816
    mtp_sliding_window_size: int = 256
    mtp_loss_weight: float = 0.3
    mtp_step_decay: float = 0.8  # Weight decay per unrolled draft step (1.0, 0.8, 0.64...)

    mtp_use_clustered_head: bool = False
    mtp_num_clusters: int = 1024
    mtp_cluster_top_k: int = 16
    mtp_cluster_loss_weight: float = 0.1  # Explicit CE supervision for cluster_proj

    # ------------------------------------------------------------------
    # Native Multimodal Front-End (Vision Dynamic Patch-Merger, Video, Log-Mel Audio)
    # ------------------------------------------------------------------
    use_multimodal: bool = True
    image_patch_size: int = 16  # Fine 16x16 patches for OCR/diagrams
    image_spatial_merge: int = 2  # 2x2 spatial merger -> effective 32x32 visual token
    image_channels: int = 3
    image_stem_hidden_mult: int = 1  # Lightweight native conv/MLP stem capacity
    video_temporal_merge: int = 2  # Pool adjacent video frames by 2x
    multimodal_bidirectional_vision: bool = True  # Intra-image bidirectional attention

    # Differentiable Log-Mel + Conv1D Audio Stem (16kHz -> 25Hz tokens)
    audio_sample_rate: int = 16_000
    audio_n_fft: int = 400  # 25ms window at 16kHz
    audio_hop_length: int = 160  # 10ms hop -> 100Hz frames
    audio_n_mels: int = 80
    audio_conv_stride_total: int = 4  # 2x2 strided conv1d -> 25Hz (40ms per audio token)

    # ------------------------------------------------------------------
    # Reasoning & Agentic Auxiliary Heads (PRM / Value / Confidence / Effort)
    # ------------------------------------------------------------------
    use_reasoning_heads: bool = True
    reasoning_head_hidden_dim: Optional[int] = None  # Defaults to dim // 4

    special_tokens: FaraiSpecialTokens = field(default_factory=FaraiSpecialTokens)
    model_type: str = "farai"
    architectures: Tuple[str, ...] = ("FaraiForCausalLM",)

    def __post_init__(self) -> None:
        if isinstance(self.special_tokens, dict):
            self.special_tokens = FaraiSpecialTokens.from_dict(self.special_tokens)
        if isinstance(self.architectures, list):
            self.architectures = tuple(self.architectures)
        self.validate()

    def validate(self) -> None:
        if self.dim <= 0 or self.depth <= 0 or self.vocab_size < 32:
            raise ValueError("dim, depth must be > 0 and vocab_size >= 32.")
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or self.num_global_kv_heads <= 0:
            raise ValueError("Attention head counts must be positive.")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})."
            )
        if self.num_heads % self.num_global_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_global_kv_heads ({self.num_global_kv_heads})."
            )
        if self.head_dim % 2 != 0 or self.global_head_dim % 2 != 0:
            raise ValueError("head_dim and global_head_dim must be even.")
        if not (0.0 < self.global_partial_rotary_factor <= 1.0):
            raise ValueError("global_partial_rotary_factor must be in (0, 1].")
        if self.global_layer_every < 1:
            raise ValueError("global_layer_every must be >= 1.")
        if self.sliding_window_size < 1:
            raise ValueError("sliding_window_size must be >= 1.")
        if self.num_experts < 1 or not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must be in [1, num_experts].")
        if self.attn_res_num_blocks < 1:
            raise ValueError("attn_res_num_blocks must be >= 1.")
        if self.use_mtp:
            if self.mtp_depth < 1 or self.mtp_num_steps < 1:
                raise ValueError("mtp_depth and mtp_num_steps must be >= 1.")
            if self.mtp_num_heads % self.mtp_num_kv_heads != 0:
                raise ValueError("mtp_num_heads must be divisible by mtp_num_kv_heads.")
            if self.mtp_head_dim % 2 != 0:
                raise ValueError("mtp_head_dim must be even.")
        if self.use_multimodal:
            if self.image_patch_size < 2 or self.image_spatial_merge < 1:
                raise ValueError("Invalid vision patch/merge settings.")
            if self.audio_conv_stride_total not in (1, 2, 4):
                raise ValueError("audio_conv_stride_total must be 1, 2, or 4.")
        if self.rope_scaling_factor < 1.0:
            raise ValueError("rope_scaling_factor must be >= 1.0.")

    def is_global_layer(self, layer_idx: int) -> bool:
        if layer_idx == self.depth - 1:
            return True
        return (layer_idx + 1) % self.global_layer_every == 0

    def estimate_params(self) -> Dict[str, int]:
        """
        Analytically compute exact parameter counts (total vs active per token)
        without allocating weights.
        """
        embed = self.vocab_size * self.dim
        lm_head = 0 if self.tie_word_embeddings else embed

        attn_total = 0
        for i in range(self.depth):
            is_g = self.is_global_layer(i)
            kv_h = self.num_global_kv_heads if is_g else self.num_kv_heads
            hd = self.global_head_dim if is_g else self.head_dim
            q_p = self.dim * (self.num_heads * hd)
            k_p = self.dim * (kv_h * hd)
            v_p = 0 if (is_g and self.global_k_eq_v) else self.dim * (kv_h * hd)
            o_p = (self.num_heads * hd) * self.dim
            norms = (2 * hd if self.qk_norm else 0) + (kv_h * hd if self.use_attention_sinks else 0)
            attn_total += q_p + k_p + v_p + o_p + norms

        # MoE per layer (3 matrices per expert: gate, up, down)
        per_expert = 3 * self.dim * self.moe_intermediate_dim
        shared_per_layer = (
            3 * self.dim * self.shared_intermediate_dim * self.num_shared_experts
            if self.num_shared_experts > 0
            else 0
        )
        router_per_layer = self.dim * self.num_experts
        moe_total = self.depth * (self.num_experts * per_expert + shared_per_layer + router_per_layer)
        moe_active = self.depth * (
            self.num_experts_per_tok * per_expert + shared_per_layer + router_per_layer
        )

        # Layer norms + AttnRes queries/norms
        layer_norms = self.depth * (
            (2 * self.dim)  # pre_attn, pre_moe
            + (2 * self.dim if self.post_norm_affine else 0)  # post_attn, post_moe
            + 2 * (2 * self.dim + 1)  # 2x AttentionResidual (query + key_norm + temp)
        )
        final_norms = (2 * self.dim + 1) + self.dim + (self.dim if self.embed_norm else 0)

        # MTP Drafter
        mtp_total = 0
        if self.use_mtp:
            mtp_embed = self.vocab_size * self.mtp_dim
            mtp_head = self.vocab_size * self.mtp_dim
            if self.mtp_use_clustered_head:
                csize = math.ceil(self.vocab_size / min(self.mtp_num_clusters, self.vocab_size))
                mtp_head = (
                    min(self.mtp_num_clusters, self.vocab_size) * csize * self.mtp_dim
                    + self.mtp_dim * min(self.mtp_num_clusters, self.vocab_size)
                )
            mtp_fusion = (
                self.dim * self.mtp_dim
                + (2 * self.mtp_dim) * self.mtp_dim
                + self.mtp_dim * self.dim  # recursive state_proj
            )
            main_kv_dim = self.num_global_kv_heads * self.global_head_dim
            mtp_block = (
                # self-attn
                self.mtp_dim * (self.mtp_num_heads * self.mtp_head_dim)
                + 2 * self.mtp_dim * (self.mtp_num_kv_heads * self.mtp_head_dim)
                + (self.mtp_num_heads * self.mtp_head_dim) * self.mtp_dim
                # cross-attn
                + self.mtp_dim * (self.mtp_num_heads * self.mtp_head_dim)
                + 2 * main_kv_dim * (self.mtp_num_kv_heads * self.mtp_head_dim)
                + (self.mtp_num_heads * self.mtp_head_dim) * self.mtp_dim
                # FFN
                + 3 * self.mtp_dim * self.mtp_intermediate_dim
            )
            mtp_total = mtp_embed + mtp_head + mtp_fusion + self.mtp_depth * mtp_block

        # Multimodal front-end
        mm_total = 0
        if self.use_multimodal:
            p_dim = self.image_channels * (self.image_patch_size**2)
            m2 = self.image_spatial_merge**2
            v_hid = self.dim * self.image_stem_hidden_mult
            mm_total += (p_dim * (self.dim // 2)) + ((self.dim // 2) * m2 * v_hid) + (v_hid * self.dim)
            # Audio conv1d stem
            mm_total += (self.audio_n_mels * self.dim * 3) + (self.dim * self.dim * 3)

        # Reasoning heads
        reason_total = 0
        if self.use_reasoning_heads:
            rh = self.reasoning_head_hidden_dim or max(64, self.dim // 4)
            reason_total = self.dim * rh + rh * 2  # value + confidence

        backbone_total = attn_total + moe_total + layer_norms + final_norms
        backbone_active = attn_total + moe_active + layer_norms + final_norms
        total = embed + lm_head + backbone_total + mtp_total + mm_total + reason_total
        active_per_token = backbone_active + reason_total  # excluding embed lookup & MTP

        return {
            "total": total,
            "active_backbone": active_per_token,
            "active_with_embed": active_per_token + embed,
            "embeddings": embed + lm_head,
            "attention": attn_total,
            "moe_total": moe_total,
            "moe_active": moe_active,
            "mtp": mtp_total,
            "multimodal": mm_total,
            "reasoning_heads": reason_total,
        }

    def estimate_memory_bytes(
        self,
        batch_size: int = 1,
        seq_len: int = 2048,
        param_bytes: int = 2,
        optimizer_states: int = 2,
    ) -> Dict[str, int]:
        """
        Estimate memory footprint for weights, mixed-precision AdamW optimizer
        states, and HybridKVCache (bounded local O(W) + global full/INT8).
        """
        params = self.estimate_params()["total"]
        weights_b = params * param_bytes
        grads_b = params * param_bytes
        optim_b = params * (4 + 4 * optimizer_states)

        local_layers = sum(not self.is_global_layer(i) for i in range(self.depth))
        global_layers = self.depth - local_layers
        local_len = min(seq_len, self.sliding_window_size + self.local_cache_spec_slack)
        local_kv = (
            local_layers
            * 2
            * batch_size
            * self.num_kv_heads
            * local_len
            * self.head_dim
            * param_bytes
        )
        g_elem = 1 if self.kv_cache_quant == "int8" else param_bytes
        global_kv = (
            global_layers
            * 2
            * batch_size
            * self.num_global_kv_heads
            * seq_len
            * self.global_head_dim
            * g_elem
        )

        return {
            "weights_bytes": weights_b,
            "grads_bytes": grads_b,
            "optimizer_bytes": optim_b,
            "training_total_bytes": weights_b + grads_b + optim_b,
            "kv_cache_bytes": local_kv + global_kv,
            "inference_total_bytes": weights_b + local_kv + global_kv,
        }

    # ------------------------------------------------------------------
    # Serialization (`config.json` / `save_pretrained` / `from_pretrained`)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["architectures"] = list(self.architectures)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FaraiConfig":
        valid = {f.name for f in fields(cls)}
        filtered: Dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid:
                continue
            if k == "special_tokens" and isinstance(v, dict):
                filtered[k] = FaraiSpecialTokens.from_dict(v)
            elif k == "architectures" and isinstance(v, list):
                filtered[k] = tuple(v)
            else:
                filtered[k] = v
        return cls(**filtered)

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_json_file(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json_string(), encoding="utf-8")
        return p

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "FaraiConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def save_pretrained(self, save_directory: Union[str, Path]) -> Path:
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        return self.to_json_file(save_dir / "config.json")

    @classmethod
    def from_pretrained(cls, path: Union[str, Path]) -> "FaraiConfig":
        p = Path(path)
        cfg_file = p if p.is_file() else (p / "config.json")
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found at {cfg_file}")
        return cls.from_json_file(cfg_file)

    # ------------------------------------------------------------------
    # Verified Model Presets
    # ------------------------------------------------------------------

    @classmethod
    def tiny(cls) -> "FaraiConfig":
        """Ultra-fast ~12M model for instant CPU unit tests and CI."""
        vocab = 4096
        return cls(
            vocab_size=vocab,
            dim=192,
            depth=6,
            global_layer_every=3,
            sliding_window_size=16,
            num_heads=6,
            num_kv_heads=2,
            head_dim=32,
            num_global_kv_heads=2,
            global_head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            num_shared_experts=1,
            moe_intermediate_dim=96,
            shared_intermediate_dim=192,
            attn_res_mode="block",
            attn_res_num_blocks=3,
            use_mtp=True,
            mtp_num_steps=3,
            mtp_dim=96,
            mtp_depth=2,
            mtp_num_heads=4,
            mtp_num_kv_heads=2,
            mtp_head_dim=24,
            mtp_intermediate_dim=192,
            mtp_sliding_window_size=16,
            mtp_use_clustered_head=False,
            mtp_num_clusters=32,
            mtp_cluster_top_k=4,
            use_multimodal=True,
            image_patch_size=8,
            image_spatial_merge=2,
            audio_n_fft=256,
            audio_hop_length=128,
            audio_n_mels=32,
            audio_conv_stride_total=4,
            chunked_ce_chunk_size=128,
            use_reasoning_heads=True,
            special_tokens=FaraiSpecialTokens.for_vocab(vocab),
        )

    @classmethod
    def small(cls) -> "FaraiConfig":
        """Compact ~35M model for local experimentation and ablations."""
        vocab = 8192
        return cls(
            vocab_size=vocab,
            dim=256,
            depth=8,
            global_layer_every=4,
            sliding_window_size=64,
            num_heads=8,
            num_kv_heads=4,
            head_dim=32,
            num_global_kv_heads=2,
            global_head_dim=64,
            num_experts=16,
            num_experts_per_tok=4,
            num_shared_experts=1,
            moe_intermediate_dim=128,
            shared_intermediate_dim=256,
            attn_res_mode="block",
            attn_res_num_blocks=4,
            use_mtp=True,
            mtp_num_steps=3,
            mtp_dim=128,
            mtp_depth=4,
            mtp_num_heads=4,
            mtp_num_kv_heads=2,
            mtp_head_dim=32,
            mtp_intermediate_dim=256,
            mtp_sliding_window_size=32,
            mtp_use_clustered_head=False,
            mtp_num_clusters=64,
            mtp_cluster_top_k=8,
            use_multimodal=True,
            image_patch_size=16,
            image_spatial_merge=2,
            audio_n_mels=64,
            chunked_ce_chunk_size=256,
            use_reasoning_heads=True,
            special_tokens=FaraiSpecialTokens.for_vocab(vocab),
        )

    @classmethod
    def base_3b(cls) -> "FaraiConfig":
        """~3.4B total / ~0.7B active validation-scale model (Phase-2 pretraining)."""
        vocab = 131_072
        return cls(
            vocab_size=vocab,
            dim=1536,
            depth=24,
            global_layer_every=6,
            sliding_window_size=1024,
            num_heads=12,
            num_kv_heads=4,
            head_dim=128,
            num_global_kv_heads=2,
            global_head_dim=256,
            num_experts=32,
            num_experts_per_tok=4,
            num_shared_experts=1,
            moe_intermediate_dim=768,
            shared_intermediate_dim=1536,
            attn_res_mode="block",
            attn_res_num_blocks=6,
            use_mtp=True,
            mtp_num_steps=3,
            mtp_dim=512,
            mtp_depth=4,
            mtp_num_heads=8,
            mtp_num_kv_heads=2,
            mtp_head_dim=64,
            mtp_intermediate_dim=1536,
            mtp_sliding_window_size=256,
            mtp_use_clustered_head=True,
            mtp_num_clusters=512,
            mtp_cluster_top_k=16,
            use_multimodal=True,
            special_tokens=FaraiSpecialTokens.for_vocab(vocab),
        )

    @classmethod
    def farai_32b_a4b(cls) -> "FaraiConfig":
        """True ~32B total / ~4.0B active flagship sweet-spot model."""
        vocab = 262_144
        return cls(
            vocab_size=vocab,
            dim=3072,
            depth=32,
            global_layer_every=6,
            sliding_window_size=1024,
            num_heads=24,
            num_kv_heads=8,
            head_dim=192,
            num_global_kv_heads=4,
            global_head_dim=256,
            num_experts=128,
            num_experts_per_tok=8,
            num_shared_experts=1,
            moe_intermediate_dim=768,
            shared_intermediate_dim=3072,
            attn_res_mode="block",
            attn_res_num_blocks=8,
            use_mtp=True,
            mtp_num_steps=3,
            mtp_dim=1024,
            mtp_depth=4,
            mtp_num_heads=8,
            mtp_num_kv_heads=4,
            mtp_head_dim=128,
            mtp_intermediate_dim=2816,
            mtp_sliding_window_size=256,
            mtp_use_clustered_head=True,
            mtp_num_clusters=1024,
            mtp_cluster_top_k=16,
            use_multimodal=True,
            special_tokens=FaraiSpecialTokens.for_vocab(vocab),
        )

    @classmethod
    def farai_120b_a12b(cls) -> "FaraiConfig":
        """Frontier ~120B total / ~12B active blueprint."""
        vocab = 262_144
        return cls(
            vocab_size=vocab,
            dim=5120,
            depth=44,
            global_layer_every=6,
            sliding_window_size=2048,
            num_heads=40,
            num_kv_heads=8,
            head_dim=192,
            num_global_kv_heads=4,
            global_head_dim=256,
            num_experts=144,
            num_experts_per_tok=6,
            num_shared_experts=1,
            moe_intermediate_dim=1152,
            shared_intermediate_dim=3584,
            attn_res_mode="block",
            attn_res_num_blocks=8,
            use_mtp=True,
            mtp_num_steps=4,
            mtp_dim=1536,
            mtp_depth=4,
            mtp_num_heads=12,
            mtp_num_kv_heads=4,
            mtp_head_dim=128,
            mtp_intermediate_dim=4096,
            mtp_sliding_window_size=512,
            mtp_use_clustered_head=True,
            mtp_num_clusters=1024,
            mtp_cluster_top_k=16,
            use_multimodal=True,
            special_tokens=FaraiSpecialTokens.for_vocab(vocab),
        )
