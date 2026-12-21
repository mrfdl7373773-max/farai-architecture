"""
Hugging Face `transformers` Ecosystem Adapter for Farai (v4 & v5 Compatible).

Provides:
  - `FaraiHFConfig(PretrainedConfig)`: lossless two-way bridge to `FaraiConfig`
  - `FaraiHFCache(Cache)`: wraps Farai's native bounded 5:1 `HybridKVCache`
    so `hf_model.generate(...)` uses Farai's exact sliding-window + global cache
  - `FaraiHFForCausalLM(PreTrainedModel, GenerationMixin)`:
      * Full `model.generate(...)` (greedy, sampling, top-p, beam search, etc.)
      * Native `save_pretrained()` / `from_pretrained()` with `.safetensors`
      * `from_farai(model)` & `to_farai()` zero-copy weight sharing
      * Compatible with PEFT (`get_peft_model`), TRL, Accelerate, and HF Hub
  - `register_farai_with_transformers()`: registers `"farai"` with `AutoConfig`
    and `AutoModelForCausalLM`
  - `export_hf_remote_code(model, save_directory, ...)`: exports a complete
    Hugging Face Hub repo with `auto_map` for `trust_remote_code=True`!

Note: `transformers` is an OPTIONAL dependency — core `farai` never requires it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from .config import FaraiConfig, FaraiSpecialTokens
from .io import save_state_dict
from .model import FaraiForCausalLM
from .modules.cache import HybridKVCache

try:
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        GenerationMixin,
        PretrainedConfig,
        PreTrainedModel,
    )
    from transformers.cache_utils import Cache
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _HAS_TRANSFORMERS = True
    _TF_MAJOR = int(transformers.__version__.split(".")[0])
except ImportError:
    _HAS_TRANSFORMERS = False
    _TF_MAJOR = 0
    PretrainedConfig = object  # type: ignore[assignment,misc]
    PreTrainedModel = object  # type: ignore[assignment,misc]
    GenerationMixin = object  # type: ignore[assignment,misc]
    Cache = object  # type: ignore[assignment,misc]
    CausalLMOutputWithPast = object  # type: ignore[assignment,misc]


def _require_transformers() -> None:
    if not _HAS_TRANSFORMERS:
        raise ImportError(
            "Hugging Face adapter requires `transformers`. Install via `pip install transformers`."
        )


class FaraiHFCache(Cache):  # type: ignore[misc]
    """
    Thin `transformers.cache_utils.Cache` wrapper around Farai's native
    bounded 5:1 `HybridKVCache`, compatible with `transformers` v4 and v5.
    """

    def __init__(self, farai_config: FaraiConfig):
        _require_transformers()
        try:
            super().__init__(layers=[])
        except TypeError:
            try:
                super().__init__()
            except TypeError:
                pass
        self.hybrid_cache = HybridKVCache(farai_config)
        self._is_user_defined = False

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.hybrid_cache.seen_tokens)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    @property
    def is_initialized(self) -> bool:
        return self.hybrid_cache.seen_tokens > 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> List[bool]:
        return [
            not self.hybrid_cache.config.is_global_layer(i)
            for i in range(self.hybrid_cache.config.depth)
        ]

    @property
    def is_croppable(self) -> bool:
        return True

    def crop(self, max_length: int) -> None:
        self.hybrid_cache.crop(int(max_length))

    def batch_repeat_interleave(self, repeats: int) -> None:
        for layer in self.hybrid_cache.layers:
            if layer.k_cache is not None:
                layer.k_cache = layer.k_cache.repeat_interleave(repeats, dim=0)
            if layer.v_cache is not None:
                layer.v_cache = layer.v_cache.repeat_interleave(repeats, dim=0)
            if layer.key_valid_mask is not None:
                layer.key_valid_mask = layer.key_valid_mask.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: Tensor) -> None:
        for layer in self.hybrid_cache.layers:
            if layer.k_cache is not None:
                layer.k_cache = layer.k_cache.index_select(0, indices)
            if layer.v_cache is not None:
                layer.v_cache = layer.v_cache.index_select(0, indices)
            if layer.key_valid_mask is not None:
                layer.key_valid_mask = layer.key_valid_mask.index_select(0, indices)

    def reorder_cache(self, beam_idx: Tensor) -> None:
        self.batch_select_indices(beam_idx)

    def __len__(self) -> int:
        return len(self.hybrid_cache)


class FaraiHFConfig(PretrainedConfig):  # type: ignore[misc]
    """Hugging Face `PretrainedConfig` mirroring every field of `FaraiConfig`."""

    model_type = "farai"

    def __init__(self, **kwargs: Any):
        _require_transformers()
        # Extract any nested Farai fields cleanly while keeping HF standard fields
        base = FaraiConfig.from_dict(kwargs) if kwargs else FaraiConfig()
        farai_dict = base.to_dict()

        # Sync HF canonical aliases
        sp = base.special_tokens
        kwargs.setdefault("vocab_size", base.vocab_size)
        kwargs.setdefault("hidden_size", base.dim)
        kwargs.setdefault("num_hidden_layers", base.depth)
        kwargs.setdefault("num_attention_heads", base.num_heads)
        kwargs.setdefault("num_key_value_heads", base.num_kv_heads)
        kwargs.setdefault(
            "max_position_embeddings",
            int(round(base.rope_original_max_pos * base.rope_scaling_factor)),
        )
        kwargs.setdefault("tie_word_embeddings", base.tie_word_embeddings)
        kwargs.setdefault("bos_token_id", sp.bos_id)
        kwargs.setdefault("eos_token_id", sp.eos_id)
        kwargs.setdefault("pad_token_id", sp.pad_id)
        kwargs.setdefault("architectures", ["FaraiHFForCausalLM"])

        merged = {**farai_dict, **kwargs}
        super().__init__(**merged)

        for k, v in farai_dict.items():
            setattr(self, k, v)
        self.hidden_size = base.dim
        self.num_hidden_layers = base.depth
        self.num_attention_heads = base.num_heads
        self.num_key_value_heads = base.num_kv_heads

    @classmethod
    def from_farai_config(cls, config: FaraiConfig) -> "FaraiHFConfig":
        return cls(**config.to_dict())

    def to_farai_config(self) -> FaraiConfig:
        raw = self.to_dict()
        # Ensure edits to HF alias attributes propagate back
        if "hidden_size" in raw and "dim" not in raw:
            raw["dim"] = raw["hidden_size"]
        if "num_hidden_layers" in raw and "depth" not in raw:
            raw["depth"] = raw["num_hidden_layers"]
        if "num_attention_heads" in raw and "num_heads" not in raw:
            raw["num_heads"] = raw["num_attention_heads"]
        if "num_key_value_heads" in raw and "num_kv_heads" not in raw:
            raw["num_kv_heads"] = raw["num_key_value_heads"]
        return FaraiConfig.from_dict(raw)


class FaraiHFForCausalLM(PreTrainedModel, GenerationMixin):  # type: ignore[misc]
    """
    Hugging Face `PreTrainedModel` + `GenerationMixin` wrapper around
    `FaraiForCausalLM`, enabling `AutoModelForCausalLM`, `.generate()`,
    PEFT, TRL, Accelerate, and Hugging Face Hub compatibility.
    """

    config_class = FaraiHFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_cache_class = True
    _supports_sdpa = True
    _tied_weights_keys = (
        {"model.lm_head.weight": "model.embed_tokens.weight"}
        if _TF_MAJOR >= 5
        else ["model.lm_head.weight"]
    )

    def __init__(self, config: FaraiHFConfig, farai_model: Optional[FaraiForCausalLM] = None):
        _require_transformers()
        super().__init__(config)
        self.model = (
            farai_model
            if farai_model is not None
            else FaraiForCausalLM(config.to_farai_config())
        )
        self.post_init()
        # transformers v5 copies `config.use_mtp` into `generation_config.use_mtp`
        # for HF's internal MTPCandidateGenerator; keep Farai's MTP separate
        # (use `farai.SpeculativeDecoder` for Farai's native MTP speculative decode).
        if getattr(self, "generation_config", None) is not None and hasattr(
            self.generation_config, "use_mtp"
        ):
            self.generation_config.use_mtp = False

    @classmethod
    def from_farai(cls, model: FaraiForCausalLM) -> "FaraiHFForCausalLM":
        """Wrap an existing `FaraiForCausalLM` with zero-copy parameter sharing."""
        hf_cfg = FaraiHFConfig.from_farai_config(model.config)
        return cls(hf_cfg, farai_model=model)

    def to_farai(self) -> FaraiForCausalLM:
        """Unwrap the underlying native `FaraiForCausalLM`."""
        return self.model

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value  # type: ignore[assignment]
        if self.model.config.tie_word_embeddings:
            self.model.tie_weights()

    def get_output_embeddings(self) -> nn.Module:
        return self.model.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.model.lm_head = new_embeddings  # type: ignore[assignment]

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        if self.model.config.tie_word_embeddings:
            if hasattr(super(), "tie_weights"):
                try:
                    super().tie_weights(*args, **kwargs)
                except Exception:
                    pass
            self.model.tie_weights()

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func: Any = None) -> None:
        if enable:
            self.model.enable_gradient_checkpointing()
        else:
            self.model.disable_gradient_checkpointing()

    def _init_weights(self, module: nn.Module) -> None:
        # Re-populate non-persistent buffers (e.g., RoPE inv_freq/axis_map,
        # audio STFT window/Mel filterbank, MoE accumulators) after meta-device init!
        if hasattr(module, "reset_buffers"):
            module.reset_buffers()

    def _prepare_cache_for_generation(
        self,
        generation_config: Any,
        model_kwargs: Dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Always provide FaraiHFCache when use_cache=True so HF `.generate()`
        # leverages Farai's native bounded 5:1 HybridKVCache!
        if getattr(generation_config, "use_cache", True):
            cache_key = "cache" if _TF_MAJOR >= 5 else "past_key_values"
            if model_kwargs.get(cache_key) is None and model_kwargs.get("past_key_values") is None:
                model_kwargs[cache_key] = FaraiHFCache(self.model.config)
        return

    def prepare_inputs_for_generation(
        self,
        input_ids: Tensor,
        past_key_values: Optional[Any] = None,
        cache: Optional[Any] = None,
        attention_mask: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        is_first_iteration: Optional[bool] = None,
        next_sequence_length: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        active_cache = cache if cache is not None else past_key_values
        has_past = (
            active_cache is not None
            and isinstance(active_cache, FaraiHFCache)
            and active_cache.get_seq_length() > 0
        )

        if has_past:
            n_keep = next_sequence_length if next_sequence_length is not None else 1
            model_input_ids = input_ids[:, -n_keep:]
            # After prefill, Farai's HybridKVCache tracks positions & masks internally
            eff_attn_mask = None
        else:
            model_input_ids = input_ids
            eff_attn_mask = attention_mask

        model_inputs: Dict[str, Any] = {
            "input_ids": model_input_ids,
            "attention_mask": eff_attn_mask,
            "use_cache": kwargs.get("use_cache", True),
        }
        if active_cache is not None:
            cache_key = "cache" if _TF_MAJOR >= 5 else "past_key_values"
            model_inputs[cache_key] = active_cache
        # Forward optional Farai multimodal / reasoning / packed kwargs on prefill
        for extra_k in ("images", "videos", "audio", "reasoning_effort", "document_ids"):
            if extra_k in kwargs and (not has_past or extra_k == "reasoning_effort"):
                model_inputs[extra_k] = kwargs[extra_k]
        return model_inputs

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_values: Optional[Any] = None,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        targets: Optional[Tensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        images: Any = None,
        videos: Any = None,
        audio: Any = None,
        reasoning_effort: Any = None,
        document_ids: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Union[CausalLMOutputWithPast, Tuple[Any, ...]]:
        _ = (inputs_embeds, kwargs)
        use_cache = bool(use_cache) if use_cache is not None else False
        return_dict = True if return_dict is None else return_dict

        active_cache = cache if cache is not None else past_key_values
        if use_cache and not isinstance(active_cache, FaraiHFCache):
            active_cache = FaraiHFCache(self.model.config)

        kv = active_cache.hybrid_cache if isinstance(active_cache, FaraiHFCache) else None

        # HF CausalLM convention: `labels` are UNSHIFTED (same alignment as input_ids),
        # whereas Farai native `targets` are pre-shifted by 1!
        eff_targets = targets
        if eff_targets is None and labels is not None and input_ids is not None:
            # Shift labels left by 1 so position t predicts input_ids[:, t+1]
            eff_targets = torch.full_like(labels, -100)
            if labels.shape[1] > 1:
                eff_targets[:, :-1] = labels[:, 1:]

        out = self.model(
            input_ids=input_ids,
            targets=eff_targets,
            attention_mask=attention_mask,
            position_ids=position_ids,
            document_ids=document_ids,
            kv_cache=kv,
            use_cache=use_cache,
            images=images,
            videos=videos,
            audio=audio,
            reasoning_effort=reasoning_effort,
            return_logits=True,
        )

        hidden_tuple = (out.hidden_states,) if output_hidden_states else None
        if not return_dict:
            items = (out.logits, active_cache, hidden_tuple)
            return ((out.loss,) + items) if out.loss is not None else items

        return CausalLMOutputWithPast(
            loss=out.loss,
            logits=out.logits,
            past_key_values=active_cache if use_cache else None,
            hidden_states=hidden_tuple,
        )


def register_farai_with_transformers(exist_ok: bool = True) -> None:
    """Register `"farai"` with `AutoConfig` and `AutoModelForCausalLM`."""
    _require_transformers()
    AutoConfig.register("farai", FaraiHFConfig, exist_ok=exist_ok)
    AutoModelForCausalLM.register(FaraiHFConfig, FaraiHFForCausalLM, exist_ok=exist_ok)


_REMOTE_CONFIG_STUB = '''"""Hugging Face Hub remote-code configuration entry point for Farai."""
from farai.hf_compat import FaraiHFConfig

__all__ = ["FaraiHFConfig"]
'''

_REMOTE_MODELING_STUB = '''"""Hugging Face Hub remote-code modeling entry point for Farai."""
from farai.hf_compat import FaraiHFCache, FaraiHFForCausalLM

__all__ = ["FaraiHFCache", "FaraiHFForCausalLM"]
'''


def export_hf_remote_code(
    model: FaraiForCausalLM,
    save_directory: Union[str, Path],
    tokenizer: Optional[Any] = None,
    max_shard_size: Union[int, str] = "5GB",
) -> Path:
    """
    Export a `FaraiForCausalLM` as a Hugging Face Hub-ready directory with:
      - `config.json` (including `auto_map` for `trust_remote_code=True`)
      - `model.safetensors` (or sharded `.safetensors` + index JSON)
      - `configuration_farai.py` & `modeling_farai.py`
      - Optional tokenizer files (if a HF tokenizer with `.save_pretrained()` is passed)
    """
    out_dir = Path(save_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save weights with `model.` prefix so `FaraiHFForCausalLM.from_pretrained()` loads cleanly!
    prefixed_sd = {f"model.{k}": v for k, v in model.state_dict().items()}
    save_state_dict(
        prefixed_sd,
        out_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )

    # Build HF config.json with auto_map
    cfg_dict = model.config.to_dict()
    sp = model.config.special_tokens
    cfg_dict.update(
        {
            "model_type": "farai",
            "architectures": ["FaraiHFForCausalLM"],
            "hidden_size": model.config.dim,
            "num_hidden_layers": model.config.depth,
            "num_attention_heads": model.config.num_heads,
            "num_key_value_heads": model.config.num_kv_heads,
            "bos_token_id": sp.bos_id,
            "eos_token_id": sp.eos_id,
            "pad_token_id": sp.pad_id,
            "auto_map": {
                "AutoConfig": "configuration_farai.FaraiHFConfig",
                "AutoModelForCausalLM": "modeling_farai.FaraiHFForCausalLM",
            },
        }
    )
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    (out_dir / "configuration_farai.py").write_text(_REMOTE_CONFIG_STUB, encoding="utf-8")
    (out_dir / "modeling_farai.py").write_text(_REMOTE_MODELING_STUB, encoding="utf-8")

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_dir))

    return out_dir
