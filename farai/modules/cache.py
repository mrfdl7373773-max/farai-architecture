"""
Production Hybrid KV Cache for Farai

Features:
  - Local sliding-window layers store at most `sliding_window + spec_slack`
    entries at rest (O(W) memory regardless of total sequence length), while
    tracking exact logical `seen_tokens` so RoPE positions and masks never drift.
    During a single `update()` a local layer temporarily holds up to
    `max(sliding_window + spec_slack, T + sliding_window)` entries so that EVERY
    query in the incoming chunk still sees its full window.
  - Global full-attention layers support both full-precision and symmetric
    per-token INT8 quantized KV storage (`kv_cache_quant="int8"`), cutting
    long-context KV VRAM by ~2x (vs bf16) / ~4x (vs fp32).
  - Exact `.crop(new_seen_tokens)` rollback for lossless speculative decoding.
    A rollback that would silently corrupt a local window is rejected with a
    clear error instead (see `LayerKVCache.crop`).
  - Tracks per-key validity (`key_padding_mask`) and `bidir_group_ids` so
    batched left-padded prefill + incremental decode stays exact.

Contract for `update()`:
  The returned `(k, v, key_valid_mask, bidir_group_ids)` always have the same
  key length, and `cache_start_pos` is the absolute position of their first key.
  Consume them before the next `update()` / `crop()` call.
"""

from __future__ import annotations

import warnings
from typing import List, Literal, Optional, Tuple, Union

import torch
from torch import Tensor

from ..config import FaraiConfig

# Smallest positive fp16 value (subnormal). INT8 scales are clamped to it so a
# scale can never underflow to 0 when stored as fp16 (which would dequantize a
# small-magnitude vector to all zeros).
_FP16_MIN_SCALE = 2.0 ** -24


def _quantize_int8(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Symmetric per-head, per-token INT8 quantization along head_dim.

    The scale is rounded to its fp16 storage precision *before* quantizing, so
    quantize and dequantize use exactly the same scale.
    """
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=_FP16_MIN_SCALE)
    scale = scale.to(torch.float16)
    q = torch.round(xf / scale.float()).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize_int8(q: Tensor, scale: Tensor, dtype: torch.dtype) -> Tensor:
    return (q.float() * scale.float()).to(dtype)


class LayerKVCache:
    """Per-layer KV cache handling either bounded local window or full/INT8 global."""

    def __init__(
        self,
        is_global: bool,
        sliding_window: Optional[int] = None,
        spec_slack: int = 16,
        quant_mode: Literal["none", "int8"] = "none",
        k_eq_v: bool = False,
    ):
        self.is_global = is_global
        self.sliding_window = None if is_global else sliding_window
        self.max_len: Optional[int] = (
            None
            if (is_global or sliding_window is None)
            else sliding_window + max(0, spec_slack)
        )
        # Only quantize global layers (local layers are already tiny O(W))
        self.quant_mode: Literal["none", "int8"] = quant_mode if is_global else "none"
        # NOTE: informational only. K and V are still stored separately, because
        # after RoPE / norms v_new generally != k_new. Only alias them if your
        # attention guarantees V is bit-for-bit K.
        self.k_eq_v = k_eq_v

        self.seen_tokens: int = 0
        self.k: Optional[Tensor] = None
        self.v: Optional[Tensor] = None
        self.k_scale: Optional[Tensor] = None
        self.v_scale: Optional[Tensor] = None
        self.key_valid_mask: Optional[Tensor] = None  # (B, S_stored) bool
        self.bidir_group_ids: Optional[Tensor] = None  # (B, S_stored) long

    @property
    def stored_len(self) -> int:
        return 0 if self.k is None else int(self.k.shape[2])

    # ------------------------------------------------------------------ helpers

    def _reset(self) -> None:
        self.k = None
        self.v = None
        self.k_scale = None
        self.v_scale = None
        self.key_valid_mask = None
        self.bidir_group_ids = None

    def _keep_last(self, n: int) -> None:
        """Keep only the last `n` stored entries (contiguous copies)."""
        self.k = self.k[:, :, -n:, :].contiguous()
        self.v = self.v[:, :, -n:, :].contiguous()
        if self.k_scale is not None:
            self.k_scale = self.k_scale[:, :, -n:, :].contiguous()
            self.v_scale = self.v_scale[:, :, -n:, :].contiguous()
        self.key_valid_mask = self.key_valid_mask[:, -n:].contiguous()
        self.bidir_group_ids = self.bidir_group_ids[:, -n:].contiguous()

    def _keep_first(self, n: int) -> None:
        """Keep only the first `n` stored entries (used by crop)."""
        self.k = self.k[:, :, :n, :]
        self.v = self.v[:, :, :n, :]
        if self.k_scale is not None:
            self.k_scale = self.k_scale[:, :, :n, :]
            self.v_scale = self.v_scale[:, :, :n, :]
        if self.key_valid_mask is not None:
            self.key_valid_mask = self.key_valid_mask[:, :n]
        if self.bidir_group_ids is not None:
            self.bidir_group_ids = self.bidir_group_ids[:, :n]

    # ------------------------------------------------------------------- update

    def update(
        self,
        k_new: Tensor,
        v_new: Tensor,
        key_valid_new: Optional[Tensor] = None,
        bidir_group_new: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor], int]:
        """
        Append new K/V states `(B, H_kv, T, D)` and return full usable
        `(k, v, key_valid_mask, bidir_group_ids, cache_start_pos)` in `k_new.dtype`.
        """
        B, _, T, _ = k_new.shape
        device = k_new.device
        dtype = k_new.dtype

        if key_valid_new is None:
            key_valid_new = torch.ones((B, T), dtype=torch.bool, device=device)
        else:
            key_valid_new = key_valid_new.to(dtype=torch.bool, device=device)

        if bidir_group_new is None:
            bidir_group_new = torch.zeros((B, T), dtype=torch.long, device=device)
        else:
            bidir_group_new = bidir_group_new.to(dtype=torch.long, device=device)

        if self.quant_mode == "int8":
            kq_new, ks_new = _quantize_int8(k_new)
            vq_new, vs_new = _quantize_int8(v_new)
            if self.k is None:
                self.k, self.k_scale = kq_new, ks_new
                self.v, self.v_scale = vq_new, vs_new
                self.key_valid_mask = key_valid_new
                self.bidir_group_ids = bidir_group_new
            else:
                self.k = torch.cat([self.k, kq_new], dim=2)
                self.k_scale = torch.cat([self.k_scale, ks_new], dim=2)
                self.v = torch.cat([self.v, vq_new], dim=2)
                self.v_scale = torch.cat([self.v_scale, vs_new], dim=2)
                self.key_valid_mask = torch.cat([self.key_valid_mask, key_valid_new], dim=1)
                self.bidir_group_ids = torch.cat([self.bidir_group_ids, bidir_group_new], dim=1)
        else:
            if self.k is None:
                self.k = k_new
                self.v = v_new
                self.key_valid_mask = key_valid_new
                self.bidir_group_ids = bidir_group_new
            else:
                self.k = torch.cat([self.k, k_new], dim=2)
                self.v = torch.cat([self.v, v_new], dim=2)
                self.key_valid_mask = torch.cat([self.key_valid_mask, key_valid_new], dim=1)
                self.bidir_group_ids = torch.cat([self.bidir_group_ids, bidir_group_new], dim=1)

        self.seen_tokens += T

        # Pre-attention trim for local sliding-window layers.
        # The FIRST query of this chunk still needs ~W older keys, and the last
        # query needs the whole chunk, so we must keep T + W entries (never just
        # max(max_len, T), which would truncate the window of early queries
        # whenever T > spec_slack + 1).
        if self.max_len is not None:
            keep = max(self.max_len, T + self.sliding_window)
            if self.k.shape[2] > keep:
                self._keep_last(keep)

        if self.quant_mode == "int8":
            k_out = _dequantize_int8(self.k, self.k_scale, dtype)
            v_out = _dequantize_int8(self.v, self.v_scale, dtype)
        else:
            k_out, v_out = self.k, self.v

        # Snapshot metadata BEFORE the post-attention trim so everything we
        # return stays aligned with k_out / v_out (same key length).
        key_valid_out = self.key_valid_mask
        bidir_out = self.bidir_group_ids
        cache_start_pos = self.seen_tokens - int(k_out.shape[2])

        # Post-attention trim: idle storage goes back to O(W + slack).
        # `_keep_last` rebinds new tensors, so the snapshots above stay intact.
        if self.max_len is not None and self.k.shape[2] > self.max_len:
            self._keep_last(self.max_len)

        return k_out, v_out, key_valid_out, bidir_out, cache_start_pos

    def get_kv(self, dtype: Optional[torch.dtype] = None) -> Tuple[Tensor, Tensor]:
        """Return currently stored (k, v), dequantizing if INT8."""
        if self.k is None or self.v is None:
            raise RuntimeError("Cannot read KV from an empty LayerKVCache.")
        if self.quant_mode == "int8":
            target_dtype = dtype or torch.float32
            return (
                _dequantize_int8(self.k, self.k_scale, target_dtype),
                _dequantize_int8(self.v, self.v_scale, target_dtype),
            )
        if dtype is not None and self.k.dtype != dtype:
            return self.k.to(dtype), self.v.to(dtype)
        return self.k, self.v

    # --------------------------------------------------------------------- crop

    def crop_error(self, new_seen_tokens: int) -> Optional[str]:
        """Return why `crop(new_seen_tokens)` is not exact, or None if it is safe."""
        if new_seen_tokens < 0 or new_seen_tokens > self.seen_tokens:
            return f"invalid crop target {new_seen_tokens} for seen_tokens={self.seen_tokens}"
        drop = self.seen_tokens - new_seen_tokens
        if drop == 0 or new_seen_tokens == 0:
            return None

        stored = self.stored_len
        # `start` > 0 only for local layers that already evicted old history.
        start = self.seen_tokens - stored
        if start > 0:
            keep = stored - drop
            need = self.sliding_window or 0
            if keep <= 0 or keep < need:
                return (
                    f"cannot roll back {drop} tokens: local window would keep only "
                    f"{max(keep, 0)} entries (< sliding_window={need}); "
                    f"rollback must be <= spec_slack"
                )
        return None

    def crop(self, new_seen_tokens: int) -> None:
        """
        Roll back the cache to `new_seen_tokens` (used by speculative decoding).

        Raises ValueError if the rollback would leave a local layer with an
        incomplete window (history was already evicted) instead of silently
        producing wrong attention later.
        """
        err = self.crop_error(new_seen_tokens)
        if err is not None:
            raise ValueError(err)

        drop = self.seen_tokens - new_seen_tokens
        if drop == 0:
            return
        if new_seen_tokens == 0 or self.k is None:
            self._reset()
            self.seen_tokens = new_seen_tokens
            return

        self._keep_first(self.k.shape[2] - drop)
        self.seen_tokens = new_seen_tokens

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.k,
            self.v,
            self.k_scale,
            self.v_scale,
            self.key_valid_mask,
            self.bidir_group_ids,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class HybridKVCache:
    """
    Full-model container managing bounded local caches and global (full or INT8)
    caches across all decoder layers, plus tracking per-sample valid token counts
    for padding-aware position IDs during incremental decoding.
    """

    def __init__(self, config: FaraiConfig):
        self.config = config
        self.layers: List[LayerKVCache] = [
            LayerKVCache(
                is_global=config.is_global_layer(i),
                sliding_window=config.sliding_window_size,
                spec_slack=config.local_cache_spec_slack,
                quant_mode=config.kv_cache_quant,
                k_eq_v=config.is_global_layer(i) and config.global_k_eq_v,
            )
            for i in range(config.depth)
        ]
        # Tracks per-batch logical 1D text position cursor (next position ID to assign)
        self.next_pos_cursor: Optional[Tensor] = None  # (B,) long

    def __getitem__(self, idx: int) -> LayerKVCache:
        return self.layers[idx]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def seen_tokens(self) -> int:
        return self.layers[0].seen_tokens if self.layers else 0

    def crop(self, new_seen_tokens: int) -> None:
        """Atomic rollback: validate every layer first, mutate only if all are OK."""
        if new_seen_tokens < 0 or new_seen_tokens > self.seen_tokens:
            raise ValueError(
                f"Invalid crop target {new_seen_tokens} for seen_tokens={self.seen_tokens}"
            )
        for i, layer_cache in enumerate(self.layers):
            err = layer_cache.crop_error(new_seen_tokens)
            if err is not None:
                raise ValueError(f"layer {i}: {err}")

        drop = self.seen_tokens - new_seen_tokens
        for layer_cache in self.layers:
            layer_cache.crop(new_seen_tokens)
        if self.next_pos_cursor is not None and drop > 0:
            self.next_pos_cursor = (self.next_pos_cursor - drop).clamp(min=0)

    def memory_bytes(self) -> int:
        return sum(lc.memory_bytes() for lc in self.layers)

    def summary(self) -> dict:
        local_bytes = sum(lc.memory_bytes() for lc in self.layers if not lc.is_global)
        global_bytes = sum(lc.memory_bytes() for lc in self.layers if lc.is_global)
        return {
            "seen_tokens": self.seen_tokens,
            "local_stored_len": next(
                (lc.stored_len for lc in self.layers if not lc.is_global), 0
            ),
            "global_stored_len": next(
                (lc.stored_len for lc in self.layers if lc.is_global), 0
            ),
            "local_bytes": local_bytes,
            "global_bytes": global_bytes,
            "total_bytes": local_bytes + global_bytes,
            "quant_mode": self.config.kv_cache_quant,
        }


class StaticLayerKVCache:
    """
    Fixed-shape pre-allocated KV cache layer for `torch.compile(mode="reduce-overhead")`
    / CUDA Graph style decoding.

    Same API as `LayerKVCache` (`update`, `get_kv`, `crop`, `crop_error`,
    `memory_bytes`, `seen_tokens`, `stored_len`) but avoids per-step `torch.cat`.

    Differences from `LayerKVCache` to keep in mind:
      - On the fast paths `update()` returns the FULL pre-allocated buffers
        (length `capacity`), not just the filled part. Unfilled slots have
        `key_valid_mask == False`, so attention MUST apply the returned mask.
      - Always full precision (no INT8).
      - Position bookkeeping (`_filled`, `seen_tokens`) is plain Python ints.
        Verify under `torch.compile` that this does not force a recompile on
        every step.
      - Local layers keep the fixed-shape fast path only for chunks with
        `T <= spec_slack`. Larger chunks (e.g. chunked prefill) take a
        dynamic-shape path so early queries still see their full window.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_cache_len: int,
        is_global: bool,
        sliding_window: Optional[int] = None,
        spec_slack: int = 16,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ):
        self.is_global = is_global
        self.sliding_window = None if is_global else sliding_window
        if is_global or sliding_window is None:
            self.capacity = int(max_cache_len)
        else:
            self.capacity = min(int(max_cache_len), int(sliding_window) + max(0, spec_slack))

        self.batch_size = int(batch_size)
        self.seen_tokens: int = 0
        self._filled: int = 0

        self.k = torch.zeros((batch_size, num_kv_heads, self.capacity, head_dim), dtype=dtype, device=device)
        self.v = torch.zeros((batch_size, num_kv_heads, self.capacity, head_dim), dtype=dtype, device=device)
        self.key_valid_mask = torch.zeros((batch_size, self.capacity), dtype=torch.bool, device=device)
        self.bidir_group_ids = torch.zeros((batch_size, self.capacity), dtype=torch.long, device=device)

    @property
    def stored_len(self) -> int:
        return self._filled

    def reset(self) -> None:
        self.seen_tokens = 0
        self._filled = 0
        self.k.zero_()
        self.v.zero_()
        self.key_valid_mask.zero_()
        self.bidir_group_ids.zero_()

    def update(
        self,
        k_new: Tensor,
        v_new: Tensor,
        key_valid_new: Optional[Tensor] = None,
        bidir_group_new: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, int]:
        B, _, T, _ = k_new.shape
        if B != self.batch_size:
            raise ValueError(
                f"StaticLayerKVCache batch_size mismatch: cache={self.batch_size}, input={B}"
            )
        device = k_new.device
        kv_valid = (
            torch.ones((B, T), dtype=torch.bool, device=device)
            if key_valid_new is None
            else key_valid_new.to(dtype=torch.bool, device=device)
        )
        kv_bidir = (
            torch.zeros((B, T), dtype=torch.long, device=device)
            if bidir_group_new is None
            else bidir_group_new.to(dtype=torch.long, device=device)
        )

        k_cast = k_new.to(dtype=self.k.dtype)
        v_cast = v_new.to(dtype=self.v.dtype)

        # Case 1: chunk fits directly into remaining capacity (nothing evicted).
        if self._filled + T <= self.capacity:
            s = self._filled
            e = s + T
            self.k[:, :, s:e, :].copy_(k_cast)
            self.v[:, :, s:e, :].copy_(v_cast)
            self.key_valid_mask[:, s:e].copy_(kv_valid)
            self.bidir_group_ids[:, s:e].copy_(kv_bidir)
            self._filled = e
            self.seen_tokens += T
            cache_start_pos = self.seen_tokens - self._filled
            return (
                self.k.to(k_new.dtype) if self.k.dtype != k_new.dtype else self.k,
                self.v.to(v_new.dtype) if self.v.dtype != v_new.dtype else self.v,
                self.key_valid_mask,
                self.bidir_group_ids,
                cache_start_pos,
            )

        # Case 2: global (or unbounded) layer overflow: nothing may be evicted.
        if self.sliding_window is None:
            raise RuntimeError(
                f"StaticLayerKVCache capacity ({self.capacity}) exceeded at seen_tokens={self.seen_tokens + T}. "
                "Increase `max_cache_len`."
            )

        # Case 3: local layer, chunk does not fit, and the fixed-shape shift below
        # would keep fewer than `sliding_window` old keys for the FIRST query of
        # the chunk (needs T <= capacity - sliding_window == spec_slack).
        # Dynamic-shape fallback: attend over [all stored | new chunk], then keep
        # only the trailing `capacity` entries in the buffers.
        if T > self.capacity - self.sliding_window:
            prev_k = self.k[:, :, : self._filled, :]
            prev_v = self.v[:, :, : self._filled, :]
            prev_val = self.key_valid_mask[:, : self._filled]
            prev_bidir = self.bidir_group_ids[:, : self._filled]

            k_all = torch.cat([prev_k, k_cast], dim=2) if self._filled > 0 else k_cast
            v_all = torch.cat([prev_v, v_cast], dim=2) if self._filled > 0 else v_cast
            val_all = torch.cat([prev_val, kv_valid], dim=1) if self._filled > 0 else kv_valid
            bidir_all = torch.cat([prev_bidir, kv_bidir], dim=1) if self._filled > 0 else kv_bidir

            self.seen_tokens += T
            cache_start_pos = self.seen_tokens - int(k_all.shape[2])

            self.k.copy_(k_all[:, :, -self.capacity :, :])
            self.v.copy_(v_all[:, :, -self.capacity :, :])
            self.key_valid_mask.copy_(val_all[:, -self.capacity :])
            self.bidir_group_ids.copy_(bidir_all[:, -self.capacity :])
            self._filled = self.capacity
            return (
                k_all.to(k_new.dtype),
                v_all.to(v_new.dtype),
                val_all,
                bidir_all,
                cache_start_pos,
            )

        # Case 4: local sliding-window steady-state shift (fixed shape, O(W)).
        keep = self.capacity - T  # >= sliding_window here
        src_start = self._filled - keep
        self.k[:, :, :keep, :].copy_(self.k[:, :, src_start : self._filled, :].clone())
        self.v[:, :, :keep, :].copy_(self.v[:, :, src_start : self._filled, :].clone())
        self.key_valid_mask[:, :keep].copy_(self.key_valid_mask[:, src_start : self._filled].clone())
        self.bidir_group_ids[:, :keep].copy_(self.bidir_group_ids[:, src_start : self._filled].clone())
        self.k[:, :, keep:, :].copy_(k_cast)
        self.v[:, :, keep:, :].copy_(v_cast)
        self.key_valid_mask[:, keep:].copy_(kv_valid)
        self.bidir_group_ids[:, keep:].copy_(kv_bidir)
        self._filled = self.capacity
        self.seen_tokens += T
        cache_start_pos = self.seen_tokens - self._filled
        return (
            self.k.to(k_new.dtype) if self.k.dtype != k_new.dtype else self.k,
            self.v.to(v_new.dtype) if self.v.dtype != v_new.dtype else self.v,
            self.key_valid_mask,
            self.bidir_group_ids,
            cache_start_pos,
        )

    def get_kv(self, dtype: Optional[torch.dtype] = None) -> Tuple[Tensor, Tensor]:
        if self._filled == 0:
            raise RuntimeError("Cannot read KV from an empty StaticLayerKVCache.")
        k = self.k[:, :, : self._filled, :]
        v = self.v[:, :, : self._filled, :]
        if dtype is not None and k.dtype != dtype:
            return k.to(dtype), v.to(dtype)
        return k, v

    # Same rollback rule as LayerKVCache (only needs seen_tokens, stored_len, sliding_window).
    crop_error = LayerKVCache.crop_error

    def crop(self, new_seen_tokens: int) -> None:
        """
        Roll back to `new_seen_tokens`. Raises ValueError if a local layer would be
        left with an incomplete window (see `LayerKVCache.crop`).
        """
        err = self.crop_error(new_seen_tokens)
        if err is not None:
            raise ValueError(err)
        drop = self.seen_tokens - new_seen_tokens
        if drop == 0:
            return
        new_filled = max(0, self._filled - drop)
        self.key_valid_mask[:, new_filled:].zero_()
        self.bidir_group_ids[:, new_filled:].zero_()
        self._filled = new_filled
        self.seen_tokens = new_seen_tokens

    def memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.k, self.v, self.key_valid_mask, self.bidir_group_ids)
        )


class StaticHybridKVCache(HybridKVCache):
    """
    Pre-allocated fixed-shape Hybrid KV Cache for `torch.compile(mode="reduce-overhead")`
    and CUDA Graph decoding. Always full precision: `config.kv_cache_quant` is ignored.
    """

    def __init__(
        self,
        config: FaraiConfig,
        batch_size: int = 1,
        max_cache_len: int = 2048,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ):
        if getattr(config, "kv_cache_quant", "none") != "none":
            warnings.warn(
                "StaticHybridKVCache always stores full-precision KV; "
                f"config.kv_cache_quant={config.kv_cache_quant!r} is ignored.",
                stacklevel=2,
            )
        self.config = config
        self.batch_size = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.layers: List[StaticLayerKVCache] = [  # type: ignore[assignment]
            StaticLayerKVCache(
                batch_size=batch_size,
                num_kv_heads=(
                    config.num_global_kv_heads if config.is_global_layer(i) else config.num_kv_heads
                ),
                head_dim=(
                    config.global_head_dim if config.is_global_layer(i) else config.head_dim
                ),
                max_cache_len=max_cache_len,
                is_global=config.is_global_layer(i),
                sliding_window=config.sliding_window_size,
                spec_slack=config.local_cache_spec_slack,
                dtype=dtype,
                device=device,
            )
            for i in range(config.depth)
        ]
        self.next_pos_cursor: Optional[Tensor] = None

    def summary(self) -> dict:
        info = super().summary()
        info["quant_mode"] = "none"  # static cache is always full precision
        return info

    def reset(self) -> None:
        for lc in self.layers:
            lc.reset()  # type: ignore[attr-defined]
        self.next_pos_cursor = None
