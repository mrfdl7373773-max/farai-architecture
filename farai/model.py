"""
Core Farai model definition (`FaraiDecoderLayer` and `FaraiForCausalLM`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import FaraiConfig
from .io import load_state_dict_from_dir, restore_tied_aliases, save_state_dict
from .modules.attention import Gemma4HybridAttention
from .modules.attn_res import AttentionResidual, BlockAttnResState
from .modules.cache import HybridKVCache, LayerKVCache
from .modules.moe import MoELayerStats, VectorizedSparseMoE
from .modules.mtp import MultiStepMTPDrafter
from .modules.multimodal import (
    AudioInput,
    ImageInput,
    NativeMultimodalFrontEnd,
    VideoInput,
)
from .modules.norm import RMSNorm, apply_logit_softcap
from .modules.reasoning import ReasoningEffort, ReasoningHeadOutput, ReasoningHeads
from .losses import chunked_cross_entropy_loss


def compute_packed_position_ids(
    document_ids: Tensor,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    """
    Vectorized O(T) per-document RoPE position reset for packed sequences.
    Whenever `document_ids` changes along the sequence axis, position IDs
    cleanly restart from `0, 1, 2, ...` with zero Python loops.
    """
    B, T = document_ids.shape
    device = document_ids.device
    if T == 0:
        return torch.zeros((B, 0), dtype=torch.long, device=device)
    idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    is_new = torch.ones((B, T), dtype=torch.bool, device=device)
    if T > 1:
        is_new[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
    if attention_mask is not None:
        mask = attention_mask.to(torch.bool)
        is_new = is_new | (~mask)
    starts = torch.where(is_new, idx, torch.zeros_like(idx))
    seg_start = torch.cummax(starts, dim=1).values
    pos = idx - seg_start
    if attention_mask is not None:
        pos = pos.masked_fill(~mask, 0)
    return pos


@dataclass
class FaraiOutput:
    logits: Optional[Tensor]
    hidden_states: Tensor
    kv_cache: Optional[HybridKVCache]
    attention_mask: Tensor
    position_ids_3d: Tensor
    loss: Optional[Tensor] = None
    lm_loss: Optional[Tensor] = None
    aux_loss: Optional[Tensor] = None
    z_loss: Optional[Tensor] = None
    mtp_loss: Optional[Tensor] = None
    mtp_cluster_loss: Optional[Tensor] = None
    reasoning: Optional[ReasoningHeadOutput] = None
    moe_metrics: Dict[str, float] = field(default_factory=dict)


class FaraiDecoderLayer(nn.Module):
    """
    Single Farai decoder layer:
      1. AttentionResidual -> Pre-Norm -> Gemma4HybridAttention -> Post-Norm -> state update
      2. AttentionResidual -> Pre-Norm -> VectorizedSparseMoE   -> Post-Norm -> state update
    """

    def __init__(self, config: FaraiConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_global = config.is_global_layer(layer_idx)

        self.attn_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.pre_attn_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.attn = Gemma4HybridAttention(config, is_global=self.is_global)
        self.post_attn_norm = RMSNorm(
            config.dim,
            eps=config.rms_norm_eps,
            elementwise_affine=config.post_norm_affine,
        )

        self.moe_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.pre_moe_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.moe = VectorizedSparseMoE(config)
        self.post_moe_norm = RMSNorm(
            config.dim,
            eps=config.rms_norm_eps,
            elementwise_affine=config.post_norm_affine,
        )

    def _run_attn_sublayer(
        self,
        candidates: List[Tensor],
        position_ids: Tensor,
        attention_mask: Optional[Tensor],
        bidir_group_ids: Optional[Tensor],
        layer_cache: Optional[LayerKVCache],
        document_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        h_attn = self.attn_res(candidates)
        attn_out, raw_kv = self.attn(
            self.pre_attn_norm(h_attn),
            position_ids=position_ids,
            attention_mask=attention_mask,
            bidir_group_ids=bidir_group_ids,
            layer_cache=layer_cache,
            document_ids=document_ids,
        )
        return self.post_attn_norm(attn_out), raw_kv

    def _run_moe_sublayer(
        self,
        candidates: List[Tensor],
        token_mask: Optional[Tensor],
    ) -> Tuple[Tensor, MoELayerStats]:
        h_moe = self.moe_res(candidates)
        moe_out, stats = self.moe(self.pre_moe_norm(h_moe), token_mask=token_mask)
        return self.post_moe_norm(moe_out), stats

    def forward(
        self,
        res_state: BlockAttnResState,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        bidir_group_ids: Optional[Tensor] = None,
        layer_cache: Optional[LayerKVCache] = None,
        return_raw_kv: bool = False,
        use_checkpoint: bool = False,
        document_ids: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tuple[Tensor, Tensor]], MoELayerStats]:
        # 1. Attention sublayer
        attn_cands = res_state.get_candidates()
        if use_checkpoint and self.training and layer_cache is None and not return_raw_kv:
            def _attn_fn(*cands: Tensor) -> Tensor:
                out, _ = self._run_attn_sublayer(
                    list(cands),
                    position_ids,
                    attention_mask,
                    bidir_group_ids,
                    None,
                    document_ids=document_ids,
                )
                return out

            post_attn = grad_checkpoint(_attn_fn, *attn_cands, use_reentrant=False)
            raw_kv = None
        else:
            post_attn, raw_kv = self._run_attn_sublayer(
                attn_cands,
                position_ids,
                attention_mask,
                bidir_group_ids,
                layer_cache,
                document_ids=document_ids,
            )
            if not return_raw_kv:
                raw_kv = None

        res_state.update(post_attn)

        # 2. Sparse MoE sublayer
        moe_cands = res_state.get_candidates()
        if use_checkpoint and self.training and layer_cache is None:
            # Capture non-grad scalar telemetry via closure; checkpoint returns tensors
            captured: List[MoELayerStats] = []

            def _moe_fn(*cands: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
                out, st = self._run_moe_sublayer(list(cands), attention_mask)
                captured.append(st)
                return out, st.aux_loss, st.z_loss

            post_moe, aux_loss, z_loss = grad_checkpoint(
                _moe_fn, *moe_cands, use_reentrant=False
            )
            last_st = captured[-1]
            stats = MoELayerStats(
                aux_loss=aux_loss,
                z_loss=z_loss,
                load_max_ratio=last_st.load_max_ratio,
                active_expert_frac=last_st.active_expert_frac,
                routing_entropy=last_st.routing_entropy,
            )
        else:
            post_moe, stats = self._run_moe_sublayer(moe_cands, attention_mask)

        res_state.update(post_moe)
        return raw_kv, stats


class FaraiForCausalLM(nn.Module):
    """
    Farai: Native Multimodal & Reasoning Sparse-MoE Transformer.

    Core architecture:
      - 5:1 Local Sliding-Window / Global Full (K=V + QK-Norm + Learned Sinks)
      - Unified Interleaved 3D M-RoPE + Global p-RoPE + YaRN context scaling
      - Scale-Consistent Block Attention Residuals (AttnRes)
      - Fused-3D Vectorized Sparse MoE with DeepSeek-V3 Aux-Loss-Free balancing
        + properly normalized Switch top-1 aux loss + Router Z-Loss
      - Dynamic-Resolution Patch-Merger Vision/Video Stem (with intra-image
        bidirectional attention) + Differentiable Log-Mel Conv1D Audio Stem
      - Multi-Step Unrolled MTP Drafter + Trained Clustered Vocab Head
      - Reasoning Auxiliary Heads (Process Value / Confidence / Effort)
      - Chunked Cross-Entropy Loss for memory-safe 262k-vocab training
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        # When embed_norm=True (default for AttnRes harmony), normalize h0 to unit RMS
        # instead of multiplying by sqrt(dim) (~55x), preventing h0 from drowning depth blocks.
        self.embed_norm: Optional[RMSNorm] = (
            RMSNorm(config.dim, eps=config.rms_norm_eps) if config.embed_norm else None
        )
        self.embed_scale = 1.0 if config.embed_norm else math.sqrt(config.dim)

        self.layers = nn.ModuleList(
            [FaraiDecoderLayer(config, layer_idx=i) for i in range(config.depth)]
        )
        self.final_attn_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.final_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.multimodal: Optional[NativeMultimodalFrontEnd] = (
            NativeMultimodalFrontEnd(config) if config.use_multimodal else None
        )
        self.mtp_drafter: Optional[MultiStepMTPDrafter] = (
            MultiStepMTPDrafter(config) if config.use_mtp else None
        )
        self.reasoning_heads: Optional[ReasoningHeads] = (
            ReasoningHeads(config) if config.use_reasoning_heads else None
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        base_std = self.config.initializer_range
        residual_std = base_std / math.sqrt(2.0 * self.config.depth)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_residual_out = any(
                    tag in name for tag in ("o_proj", "down_proj", "cross_o_proj")
                )
                std = residual_std if is_residual_out else base_std
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Preserve specialized architectural initializations
        for module in self.modules():
            if isinstance(module, AttentionResidual):
                nn.init.zeros_(module.query)
                nn.init.zeros_(module.log_scale)
            elif isinstance(module, Gemma4HybridAttention):
                if module.sink_key is not None:
                    nn.init.zeros_(module.sink_key)
            elif isinstance(module, VectorizedSparseMoE):
                nn.init.normal_(module.router.weight, mean=0.0, std=base_std * 0.5)
                nn.init.normal_(module.w_gate_up, mean=0.0, std=base_std)
                nn.init.normal_(module.w_down, mean=0.0, std=residual_std)
                module.expert_bias.zero_()
            elif isinstance(module, ReasoningHeads):
                nn.init.zeros_(module.effort_embed.weight)
                nn.init.zeros_(module.value_proj.weight)
                nn.init.zeros_(module.value_proj.bias)
                nn.init.zeros_(module.conf_proj.weight)
                nn.init.zeros_(module.conf_proj.bias)

        if (
            self.mtp_drafter is not None
            and self.mtp_drafter.clustered_head is not None
        ):
            self.mtp_drafter.clustered_head.sync_centroids_from_weights()

    @torch.no_grad()
    def update_moe_biases(
        self,
        rate: Optional[float] = None,
        sync_distributed: bool = True,
    ) -> None:
        """Apply DeepSeek-V3 dynamic expert-load bias updates across all layers (DDP/FSDP-synced)."""
        for layer in self.layers:
            layer.moe.update_expert_bias(rate=rate, sync_distributed=sync_distributed)

    def tie_weights(self) -> None:
        """Re-tie `lm_head.weight` to `embed_tokens.weight` when configured."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def resize_token_embeddings(
        self,
        new_vocab_size: int,
        pad_to_multiple_of: Optional[int] = None,
    ) -> nn.Embedding:
        """
        Resize vocabulary embeddings, LM head (preserving weight tying), and MTP
        drafter heads cleanly so users can pair `FaraiForCausalLM` with ANY tokenizer.
        """
        if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
            new_vocab_size = int(
                math.ceil(new_vocab_size / pad_to_multiple_of) * pad_to_multiple_of
            )
        if new_vocab_size < 32:
            raise ValueError(f"new_vocab_size must be >= 32, got {new_vocab_size}")

        old_vocab = self.embed_tokens.num_embeddings
        if new_vocab_size == old_vocab:
            return self.embed_tokens

        device = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        n_copy = min(old_vocab, new_vocab_size)
        std = self.config.initializer_range

        new_emb = nn.Embedding(new_vocab_size, self.config.dim, device=device, dtype=dtype)
        nn.init.normal_(new_emb.weight, mean=0.0, std=std)
        new_emb.weight[:n_copy].copy_(self.embed_tokens.weight[:n_copy])
        self.embed_tokens = new_emb

        new_head = nn.Linear(
            self.config.dim, new_vocab_size, bias=False, device=device, dtype=dtype
        )
        if self.config.tie_word_embeddings:
            new_head.weight = self.embed_tokens.weight
        else:
            nn.init.normal_(new_head.weight, mean=0.0, std=std)
            new_head.weight[:n_copy].copy_(self.lm_head.weight[:n_copy])
        self.lm_head = new_head

        self.config.vocab_size = new_vocab_size
        if self.mtp_drafter is not None:
            self.mtp_drafter.resize_vocab(new_vocab_size)

        return self.embed_tokens

    def enable_gradient_checkpointing(self) -> None:
        self.config.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.config.gradient_checkpointing = False

    def freeze_backbone(self, freeze_embeddings: bool = False) -> None:
        """Freeze decoder layers (and optionally embeddings) for multimodal / head tuning."""
        for p in self.layers.parameters():
            p.requires_grad_(False)
        for p in self.final_attn_res.parameters():
            p.requires_grad_(False)
        for p in self.final_norm.parameters():
            p.requires_grad_(False)
        if freeze_embeddings:
            for p in self.embed_tokens.parameters():
                p.requires_grad_(False)
            if self.embed_norm is not None:
                for p in self.embed_norm.parameters():
                    p.requires_grad_(False)
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

    def freeze_multimodal(self) -> None:
        if self.multimodal is not None:
            for p in self.multimodal.parameters():
                p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def save_pretrained(
        self,
        save_directory: Union[str, Path],
        safe_serialization: bool = True,
        max_shard_size: Union[int, str] = "5GB",
    ) -> Path:
        """
        Save `config.json` and model weights (single or sharded `.safetensors`
        by default, automatically handling tied embeddings).
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(save_dir)
        save_state_dict(
            self.state_dict(),
            save_dir,
            safe_serialization=safe_serialization,
            max_shard_size=max_shard_size,
            metadata={"architecture": "FaraiForCausalLM"},
        )
        return save_dir

    @classmethod
    def from_pretrained(
        cls,
        load_directory: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
        strict: bool = True,
    ) -> "FaraiForCausalLM":
        """
        Load `FaraiConfig` + single/sharded `.safetensors` or `.bin` weights
        from `load_directory`, restoring tied embeddings cleanly.
        """
        load_dir = Path(load_directory)
        config = FaraiConfig.from_pretrained(load_dir)
        model = cls(config)
        sd, tied_aliases = load_state_dict_from_dir(load_dir, device="cpu")
        sd = restore_tied_aliases(sd, tied_aliases)
        if config.tie_word_embeddings and "lm_head.weight" not in sd and "embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["embed_tokens.weight"]
        model.load_state_dict(sd, strict=strict)
        model.tie_weights()
        if dtype is not None:
            model = model.to(dtype=dtype)
        model = model.to(device=device)
        return model

    def summary(self) -> str:
        counts = self.parameter_count()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        mem = self.config.estimate_memory_bytes()
        return (
            f"FaraiForCausalLM(dim={self.config.dim}, depth={self.config.depth}, "
            f"experts={self.config.num_experts}x{self.config.num_experts_per_tok}, "
            f"vocab={self.config.vocab_size:,}, "
            f"total={counts['actual_total']/1e6:.2f}M, "
            f"active={counts['active_backbone']/1e6:.2f}M, "
            f"trainable={trainable/1e6:.2f}M ({100.0*trainable/max(1, counts['actual_total']):.2f}%), "
            f"bf16_weights={mem['weights_bytes']/1e6:.1f}MB)"
        )

    def parameter_count(self) -> Dict[str, int]:
        """Return actual instantiated parameter counts + analytical active estimate."""
        actual_total = sum(p.numel() for p in self.parameters())
        est = self.config.estimate_params()
        est["actual_total"] = actual_total
        return est

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        targets: Optional[Tensor] = None,
        kv_cache: Optional[HybridKVCache] = None,
        use_cache: bool = False,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        return_logits: Optional[bool] = None,
        return_reasoning_heads: bool = False,
        document_ids: Optional[Tensor] = None,
    ) -> FaraiOutput:
        B, T = input_ids.shape
        device = input_ids.device

        if use_cache and kv_cache is None:
            kv_cache = HybridKVCache(self.config)
        active_cache = kv_cache if (use_cache or kv_cache is not None) else None

        # Normalize step attention_mask if caller passed full-history mask during cached decode
        step_attn_mask = attention_mask
        if step_attn_mask is not None and step_attn_mask.shape[1] != T:
            if step_attn_mask.shape[1] > T:
                step_attn_mask = step_attn_mask[:, -T:]
            else:
                raise ValueError(
                    f"attention_mask length ({step_attn_mask.shape[1]}) < input_ids length ({T})."
                )

        # 1. Embed text tokens & fuse optional native multimodal inputs
        h_text = self.embed_tokens(input_ids) * self.embed_scale
        if self.embed_norm is not None:
            h_text = self.embed_norm(h_text)

        pos_offset = (
            active_cache.next_pos_cursor.to(device)
            if (active_cache is not None and active_cache.next_pos_cursor is not None)
            else torch.zeros(B, dtype=torch.long, device=device)
        )

        has_media = images is not None or videos is not None or audio is not None
        if has_media and self.multimodal is None:
            raise RuntimeError(
                "Received multimodal inputs (images/videos/audio) while config.use_multimodal=False."
            )

        if self.multimodal is not None:
            mm_batch = self.multimodal.build_batch(
                input_ids=input_ids,
                text_embeds=h_text,
                attention_mask=step_attn_mask,
                targets=targets,
                images=images,
                videos=videos,
                audio=audio,
                pos_offset=pos_offset,
            )
            h0 = mm_batch.inputs_embeds
            pos_3d = mm_batch.position_ids_3d
            eff_mask = mm_batch.attention_mask
            bidir_ids: Optional[Tensor] = mm_batch.bidir_group_ids if has_media else None
            eff_targets = mm_batch.targets
            next_cursor = mm_batch.next_pos_cursor
        else:
            eff_mask = (
                torch.ones((B, T), dtype=torch.bool, device=device)
                if step_attn_mask is None
                else step_attn_mask.to(dtype=torch.bool, device=device)
            )
            rel_pos = (eff_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            pos_1d = (rel_pos + pos_offset.unsqueeze(1)).masked_fill(~eff_mask, 0)
            h0 = h_text
            pos_3d = pos_1d.unsqueeze(1).expand(B, 3, T).contiguous()
            bidir_ids = None
            eff_targets = targets
            next_cursor = pos_offset + eff_mask.long().sum(dim=-1)

        # Automatic per-document RoPE position reset for packed sequences
        eff_doc_ids = document_ids
        if eff_doc_ids is not None:
            if has_media:
                raise ValueError(
                    "Packed `document_ids` cannot currently be combined with raw media splicing in one call; "
                    "pass pre-aligned batches or text-only packed sequences."
                )
            if eff_doc_ids.shape != (B, h0.shape[1]):
                raise ValueError(
                    f"document_ids shape {tuple(eff_doc_ids.shape)} != ({B}, {h0.shape[1]})"
                )
            if position_ids is None:
                packed_pos = compute_packed_position_ids(eff_doc_ids, eff_mask)
                pos_3d = packed_pos.unsqueeze(1).expand(B, 3, -1).contiguous()

        # Allow explicit caller position_ids override (1D or 3D)
        if position_ids is not None:
            if position_ids.ndim == 2:
                pos_3d = position_ids.unsqueeze(1).expand(B, 3, -1).contiguous()
            elif position_ids.ndim == 3 and position_ids.shape[1] == 3:
                pos_3d = position_ids
            else:
                raise ValueError(
                    f"position_ids must be (B, T) or (B, 3, T), got {tuple(position_ids.shape)}"
                )

        if active_cache is not None:
            active_cache.next_pos_cursor = next_cursor

        # Optional reasoning effort conditioning bias
        if reasoning_effort is not None and self.reasoning_heads is not None:
            eb = self.reasoning_heads.get_effort_bias(reasoning_effort, device, h0.dtype)
            if eb is not None:
                h0 = h0 + eb

        # 2. Initialize Scale-Consistent Block / Full Attention Residual state
        total_sublayers = self.config.depth * 2
        sublayers_per_block = max(
            1, math.ceil(total_sublayers / self.config.attn_res_num_blocks)
        )
        res_state = BlockAttnResState(
            initial_state=h0,
            mode=self.config.attn_res_mode,
            sublayers_per_block=sublayers_per_block,
            reduce=self.config.attn_res_block_reduce,
        )

        # 3. Run Decoder Stack
        total_aux = torch.zeros((), device=device, dtype=torch.float32)
        total_z = torch.zeros((), device=device, dtype=torch.float32)
        max_ratios: List[Union[float, Tensor]] = []
        active_fracs: List[Union[float, Tensor]] = []
        entropies: List[Union[float, Tensor]] = []

        need_final_kv_for_mtp = (
            eff_targets is not None and self.mtp_drafter is not None and h0.shape[1] > 1
        )
        final_layer_kv: Optional[Tuple[Tensor, Tensor]] = None

        for i, layer in enumerate(self.layers):
            lc = active_cache[i] if active_cache is not None else None
            is_last = i == self.config.depth - 1
            raw_kv, moe_st = layer(
                res_state=res_state,
                position_ids=pos_3d,
                attention_mask=eff_mask,
                bidir_group_ids=bidir_ids,
                layer_cache=lc,
                return_raw_kv=(is_last and need_final_kv_for_mtp),
                use_checkpoint=self.config.gradient_checkpointing,
                document_ids=eff_doc_ids,
            )
            if is_last and raw_kv is not None:
                final_layer_kv = raw_kv

            total_aux = total_aux + moe_st.aux_loss
            total_z = total_z + moe_st.z_loss
            max_ratios.append(moe_st.load_max_ratio)
            active_fracs.append(moe_st.active_expert_frac)
            entropies.append(moe_st.routing_entropy)

        mean_aux = total_aux / float(self.config.depth)
        mean_z = total_z / float(self.config.depth)
        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if is_compiling:
            moe_metrics: Dict[str, float] = {}
        else:
            def _avg_stat(vals: List[Union[float, Tensor]]) -> float:
                if not vals:
                    return 0.0
                total = 0.0
                for v in vals:
                    total += float(v.item()) if isinstance(v, Tensor) else float(v)
                return total / len(vals)

            moe_metrics = {
                "load_max_ratio": _avg_stat(max_ratios),
                "active_expert_frac": _avg_stat(active_fracs),
                "routing_entropy": _avg_stat(entropies),
            }

        # 4. Final Attention Residual aggregation + Final RMSNorm
        hidden_states = self.final_norm(self.final_attn_res(res_state.get_candidates()))

        # Reasoning auxiliary heads (value/PRM & confidence)
        reasoning_out: Optional[ReasoningHeadOutput] = None
        if return_reasoning_heads and self.reasoning_heads is not None:
            reasoning_out = self.reasoning_heads(hidden_states)

        # 5. Memory-safe Logits & Losses
        # When training (targets given) and return_logits is None, skip materializing
        # full (B, T, vocab_size) logits and use exact ChunkedCrossEntropyLoss!
        should_materialize_logits = (
            return_logits if return_logits is not None else (eff_targets is None)
        )

        logits: Optional[Tensor] = None
        if should_materialize_logits:
            logits = apply_logit_softcap(
                self.lm_head(hidden_states), self.config.final_logit_softcap
            )

        loss: Optional[Tensor] = None
        lm_loss: Optional[Tensor] = None
        mtp_loss: Optional[Tensor] = None
        mtp_cluster_loss: Optional[Tensor] = None

        if eff_targets is not None:
            if logits is not None:
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    eff_targets.reshape(-1),
                    ignore_index=-100,
                )
            else:
                lm_loss = chunked_cross_entropy_loss(
                    hidden_states=hidden_states,
                    weight=self.lm_head.weight,
                    targets=eff_targets,
                    softcap=self.config.final_logit_softcap,
                    chunk_size=self.config.chunked_ce_chunk_size,
                )

            loss = (
                lm_loss
                + self.config.router_aux_loss_coef * mean_aux
                + self.config.router_z_loss_coef * mean_z
            )

            # Multi-Step Unrolled MTP Drafter Loss
            if (
                self.mtp_drafter is not None
                and final_layer_kv is not None
                and h0.shape[1] > 1
            ):
                mtp_out = self.mtp_drafter.compute_unrolled_loss(
                    main_hidden_states=hidden_states,
                    targets=eff_targets,
                    main_last_kv=final_layer_kv,
                    attention_mask=eff_mask,
                    document_ids=eff_doc_ids,
                )
                mtp_loss = mtp_out.lm_loss
                mtp_cluster_loss = mtp_out.cluster_loss
                loss = loss + self.config.mtp_loss_weight * mtp_out.total_loss

        return FaraiOutput(
            logits=logits,
            hidden_states=hidden_states,
            kv_cache=active_cache,
            attention_mask=eff_mask,
            position_ids_3d=pos_3d,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=mean_aux,
            z_loss=mean_z,
            mtp_loss=mtp_loss,
            mtp_cluster_loss=mtp_cluster_loss,
            reasoning=reasoning_out,
            moe_metrics=moe_metrics,
        )
