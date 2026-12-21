"""
Native Unified Multimodal Front-End for Farai.

Upgrades over v1:
  1. Dynamic-Resolution Vision & Video Patch-Merger Stem (`DynamicVisionStem`):
     - Fine 16x16 patches -> native local MLP/norm stem -> 2x2 spatial merger
       -> projection to `dim` (rich local OCR/diagram features without heavy ViT).
     - ZERO hard `max_grid_size` limit: supports arbitrary aspect ratios and
       resolutions via 3D M-RoPE `(t, row, col)` coordinates emitted directly!
     - Native video support `(F, C, H, W)` with configurable temporal pooling.
  2. Differentiable Log-Mel + Strided Conv1D Audio Stem (`NativeAudioStem`):
     - Pure-PyTorch STFT -> HTK Mel filterbank -> Log compression -> per-clip
       RMS normalization -> 2-layer strided Conv1D (16kHz -> 25Hz tokens).
     - Phase-invariant and amplitude-invariant (unlike raw waveform linear proj).
  3. Bug-Free Per-Sample Multimodal Splicing (`MultimodalInputBuilder`):
     - Handles heterogeneous batches (e.g. sample 0 has 2 different-sized images
       + 1 audio clip, sample 1 is text-only, sample 2 has a video!).
     - Emits aligned `(inputs_embeds, position_ids_3d, attention_mask,
       bidir_group_ids, aligned_targets)` in one clean pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import FaraiConfig
from .norm import RMSNorm


def _build_mel_filterbank(
    n_fft: int,
    n_mels: int,
    sample_rate: int,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> Tensor:
    """Analytical HTK Mel filterbank matrix of shape `(n_fft // 2 + 1, n_mels)`."""
    if f_max is None:
        f_max = sample_rate / 2.0

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: Tensor) -> Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)

    fb = torch.zeros((n_freqs, n_mels), dtype=torch.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(1e-6, float(center - left))
        down = (right - fft_freqs) / max(1e-6, float(right - center))
        fb[:, m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class DynamicVisionStem(nn.Module):
    """
    Lightweight native Vision/Video patch-merger stem with zero fixed grid cap.
    Patchifies `(C, H, W)` into `P x P` patches, applies a local feature stem,
    merges `M x M` adjacent patches into rich visual tokens, and returns both
    embeddings and their exact `(H_m, W_m)` 2D grid coordinates for 3D M-RoPE.
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.dim = config.dim
        self.patch_size = config.image_patch_size
        self.spatial_merge = config.image_spatial_merge
        self.channels = config.image_channels
        self.video_temporal_merge = config.video_temporal_merge

        patch_dim = self.channels * (self.patch_size**2)
        local_dim = max(64, config.dim // 2)
        merged_dim = local_dim * (self.spatial_merge**2)
        hidden_dim = config.dim * config.image_stem_hidden_mult

        self.patch_embed = nn.Linear(patch_dim, local_dim, bias=False)
        self.patch_norm = RMSNorm(local_dim, eps=config.rms_norm_eps)
        self.merger_fc1 = nn.Linear(merged_dim, hidden_dim, bias=False)
        self.merger_fc2 = nn.Linear(hidden_dim, config.dim, bias=False)
        self.out_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    def encode_image(self, image: Tensor) -> Tuple[Tensor, int, int]:
        """
        Encode a single image `(C, H, W)` (or `(1, C, H, W)`) of arbitrary size.

        Returns:
            tokens: (H_m * W_m, dim)
            H_m, W_m: merged 2D grid height and width (for 3D M-RoPE)
        """
        if image.ndim == 4:
            if image.shape[0] != 1:
                raise ValueError("encode_image expects a single image (C, H, W).")
            image = image.squeeze(0)
        C, H, W = image.shape
        if C != self.channels:
            raise ValueError(f"Expected {self.channels} image channels, got {C}.")

        unit = self.patch_size * self.spatial_merge
        pad_h = (unit - H % unit) % unit
        pad_w = (unit - W % unit) % unit
        if pad_h > 0 or pad_w > 0:
            image = F.pad(image, (0, pad_w, 0, pad_h))

        H_pad, W_pad = image.shape[1], image.shape[2]
        P = self.patch_size
        M = self.spatial_merge
        H_p, W_p = H_pad // P, W_pad // P
        H_m, W_m = H_p // M, W_p // M

        # (C, H_p, P, W_p, P) -> (H_p, W_p, C*P*P)
        patches = (
            image.view(C, H_p, P, W_p, P)
            .permute(1, 3, 0, 2, 4)
            .contiguous()
            .view(H_p, W_p, C * P * P)
        )
        local = F.gelu(self.patch_norm(self.patch_embed(patches)), approximate="tanh")

        # 2x2 (M x M) spatial merge: (H_m, M, W_m, M, local_dim) -> (H_m * W_m, M*M*local_dim)
        merged = (
            local.view(H_m, M, W_m, M, -1)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .view(H_m * W_m, -1)
        )
        out = self.merger_fc2(F.gelu(self.merger_fc1(merged), approximate="tanh"))
        return self.out_norm(out), H_m, W_m

    def encode_video(self, video: Tensor) -> Tuple[Tensor, int, int, int]:
        """
        Encode a single video `(F, C, H, W)` with optional temporal pooling.

        Returns:
            tokens: (F_m * H_m * W_m, dim)
            F_m, H_m, W_m: merged temporal and spatial grid dimensions
        """
        if video.ndim != 4:
            raise ValueError(f"Expected video (F, C, H, W), got {tuple(video.shape)}")
        num_frames = video.shape[0]
        frame_tokens = []
        H_m = W_m = 0
        for f in range(num_frames):
            toks, H_m, W_m = self.encode_image(video[f])
            frame_tokens.append(toks)
        stacked = torch.stack(frame_tokens, dim=0)  # (F, H_m*W_m, D)

        tm = self.video_temporal_merge
        if tm > 1 and num_frames >= tm:
            rem = num_frames % tm
            if rem != 0:
                pad_frames = stacked[-1:].expand(tm - rem, -1, -1)
                stacked = torch.cat([stacked, pad_frames], dim=0)
            F_m = stacked.shape[0] // tm
            stacked = stacked.view(F_m, tm, H_m * W_m, self.dim).mean(dim=1)
        else:
            F_m = stacked.shape[0]

        return stacked.reshape(F_m * H_m * W_m, self.dim), F_m, H_m, W_m


class NativeAudioStem(nn.Module):
    """
    Differentiable Log-Mel Spectrogram + Strided Conv1D Audio Stem.
    Converts raw 16kHz waveforms into amplitude- and phase-invariant 25Hz
    embeddings natively inside PyTorch with zero external audio dependencies.
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.dim = config.dim
        self.n_fft = config.audio_n_fft
        self.hop_length = config.audio_hop_length
        self.n_mels = config.audio_n_mels
        self.sample_rate = config.audio_sample_rate

        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.register_buffer(
            "mel_fb",
            _build_mel_filterbank(
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                sample_rate=config.audio_sample_rate,
            ),
            persistent=False,
        )

        stride1 = 2 if config.audio_conv_stride_total >= 2 else 1
        stride2 = 2 if config.audio_conv_stride_total >= 4 else 1
        self.conv1 = nn.Conv1d(
            self.n_mels, config.dim, kernel_size=3, stride=stride1, padding=1, bias=False
        )
        self.conv2 = nn.Conv1d(
            config.dim, config.dim, kernel_size=3, stride=stride2, padding=1, bias=False
        )
        self.out_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    @torch.no_grad()
    def reset_buffers(self) -> None:
        """Re-populate non-persistent STFT window & Mel filterbank after meta init."""
        dev = self.window.device
        if dev.type == "meta":
            return
        self.window.copy_(torch.hann_window(self.n_fft, device=dev, dtype=self.window.dtype))
        fb = _build_mel_filterbank(
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            sample_rate=self.sample_rate,
        ).to(device=dev, dtype=self.mel_fb.dtype)
        self.mel_fb.copy_(fb)

    def encode_audio(self, waveform: Tensor) -> Tensor:
        """
        Args:
            waveform: `(L,)` or `(1, L)` raw audio tensor (16kHz)
        Returns:
            audio_tokens: `(T_audio, dim)`
        """
        orig_dtype = waveform.dtype
        if waveform.ndim == 2:
            waveform = waveform.squeeze(0)
        if waveform.ndim != 1:
            raise ValueError(f"Expected 1D audio waveform, got {tuple(waveform.shape)}")

        w_fp32 = waveform.float()
        if w_fp32.numel() < self.n_fft:
            w_fp32 = F.pad(w_fp32, (0, self.n_fft - w_fp32.numel()))

        # Per-clip RMS normalization for amplitude invariance
        rms = torch.sqrt(w_fp32.pow(2).mean() + 1e-8)
        w_fp32 = w_fp32 / rms

        stft = torch.stft(
            w_fp32,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(w_fp32.device),
            return_complex=True,
        )  # (n_freqs, T_frames)
        power = stft.abs().pow(2)
        mel = torch.matmul(power.transpose(0, 1), self.mel_fb.to(w_fp32.device))  # (T_frames, n_mels)
        log_mel = torch.log(mel.clamp(min=1e-6))
        # Per-clip standardization across time
        log_mel = (log_mel - log_mel.mean(dim=0, keepdim=True)) / (
            log_mel.std(dim=0, keepdim=True).clamp(min=1e-5)
        )

        # Conv1d expects (1, C, T)
        x = log_mel.transpose(0, 1).unsqueeze(0).to(orig_dtype)
        x = F.gelu(self.conv1(x), approximate="tanh")
        x = F.gelu(self.conv2(x), approximate="tanh")
        x = x.squeeze(0).transpose(0, 1)  # (T_audio, dim)
        return self.out_norm(x)


@dataclass
class MultimodalBatch:
    inputs_embeds: Tensor  # (B, T_out, D)
    position_ids_3d: Tensor  # (B, 3, T_out)
    attention_mask: Tensor  # (B, T_out) bool
    bidir_group_ids: Tensor  # (B, T_out) long
    targets: Optional[Tensor]  # (B, T_out) long or None
    next_pos_cursor: Tensor  # (B,) long — next 1D position after this chunk


# Accepted multimodal input types:
#   - None
#   - Batched tensor: images (B, C, H, W), videos (B, F, C, H, W), audio (B, L)
#   - Per-sample nested list: List[List[Tensor]] (allows variable count & resolution per sample!)
ImageInput = Optional[Union[Tensor, Sequence[Sequence[Tensor]]]]
VideoInput = Optional[Union[Tensor, Sequence[Sequence[Tensor]]]]
AudioInput = Optional[Union[Tensor, Sequence[Sequence[Tensor]]]]


def _normalize_per_sample(
    data: Optional[Union[Tensor, Sequence[Sequence[Tensor]]]],
    batch_size: int,
    batched_ndim: int,
) -> List[List[Tensor]]:
    if data is None:
        return [[] for _ in range(batch_size)]
    if isinstance(data, Tensor):
        if data.ndim == batched_ndim:
            if data.shape[0] != batch_size:
                raise ValueError(
                    f"Batch size mismatch: expected {batch_size}, got {data.shape[0]}"
                )
            return [[data[b]] for b in range(batch_size)]
        raise ValueError(f"Expected {batched_ndim}D batched tensor, got {data.ndim}D.")
    if len(data) != batch_size:
        raise ValueError(
            f"Per-sample multimodal list length ({len(data)}) != batch_size ({batch_size})."
        )
    return [list(items) for items in data]


class NativeMultimodalFrontEnd(nn.Module):
    """
    Unified native multimodal encoder + bug-free per-sample splicer & 3D M-RoPE
    coordinate builder.

    Supports two clean modes per sample:
      - **In-place placeholder splicing**: if a sample contains `<|image_pad|>`
        (or `<|video_pad|>` / `<|audio_pad|>`), each contiguous placeholder run
        (or single placeholder token!) is replaced cleanly with that item's
        encoded embeddings — NO fixed count crash!
      - **Automatic prefix prepending**: if a sample provides images/videos/audio
        without placeholders in `input_ids`, they are cleanly prepended before
        that sample's text tokens with `-100` target masking and proper padding.
    """

    def __init__(self, config: FaraiConfig):
        super().__init__()
        self.config = config
        self.vision = DynamicVisionStem(config)
        self.audio = NativeAudioStem(config)

    def build_batch(
        self,
        input_ids: Tensor,
        text_embeds: Tensor,
        attention_mask: Optional[Tensor] = None,
        targets: Optional[Tensor] = None,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
        pos_offset: Optional[Tensor] = None,
    ) -> MultimodalBatch:
        B, T, D = text_embeds.shape
        device = text_embeds.device
        dtype = text_embeds.dtype
        sp = self.config.special_tokens

        if attention_mask is None:
            attn_mask = torch.ones((B, T), dtype=torch.bool, device=device)
        else:
            attn_mask = attention_mask.to(dtype=torch.bool, device=device)

        if pos_offset is None:
            pos_offset = torch.zeros(B, dtype=torch.long, device=device)

        # Fast text-only path (zero Python per-sample loop overhead!)
        if images is None and videos is None and audio is None:
            # Padding-aware 1D positions -> broadcast to 3D (t==h==w)
            rel_pos = (attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            pos_1d = rel_pos + pos_offset.unsqueeze(1)
            pos_1d = pos_1d.masked_fill(~attn_mask, 0)
            pos_3d = pos_1d.unsqueeze(1).expand(B, 3, T).contiguous()
            next_cursor = pos_offset + attn_mask.long().sum(dim=-1)
            bidir = torch.zeros((B, T), dtype=torch.long, device=device)
            return MultimodalBatch(
                inputs_embeds=text_embeds,
                position_ids_3d=pos_3d,
                attention_mask=attn_mask,
                bidir_group_ids=bidir,
                targets=targets,
                next_pos_cursor=next_cursor,
            )

        per_sample_imgs = _normalize_per_sample(images, B, batched_ndim=4)
        per_sample_vids = _normalize_per_sample(videos, B, batched_ndim=5)
        per_sample_auds = _normalize_per_sample(audio, B, batched_ndim=2)

        sample_embeds: List[Tensor] = []
        sample_pos3d: List[Tensor] = []
        sample_valid: List[Tensor] = []
        sample_bidir: List[Tensor] = []
        sample_targets: List[Optional[Tensor]] = []
        next_cursors: List[int] = []

        use_bidir = self.config.multimodal_bidirectional_vision

        for b in range(B):
            img_list = per_sample_imgs[b]
            vid_list = per_sample_vids[b]
            aud_list = per_sample_auds[b]

            ids_b = input_ids[b]
            emb_b = text_embeds[b]
            mask_b = attn_mask[b]
            tgt_b = targets[b] if targets is not None else None

            # Encode this sample's media items
            enc_imgs = [self.vision.encode_image(im.to(device=device, dtype=dtype)) for im in img_list]
            enc_vids = [self.vision.encode_video(vd.to(device=device, dtype=dtype)) for vd in vid_list]
            enc_auds = [self.audio.encode_audio(au.to(device=device, dtype=dtype)) for au in aud_list]

            # Build chunks dynamically in sequence order
            chunks_emb: List[Tensor] = []
            chunks_pos: List[Tensor] = []  # each (3, L_c)
            chunks_val: List[Tensor] = []
            chunks_bidir: List[Tensor] = []
            chunks_tgt: List[Tensor] = []

            cursor = int(pos_offset[b].item())
            next_group_id = 1
            img_ptr = vid_ptr = aud_ptr = 0

            def _append_image(toks: Tensor, H_m: int, W_m: int) -> None:
                nonlocal cursor, next_group_id
                L_im = toks.shape[0]
                t_c = torch.full((L_im,), cursor, dtype=torch.long, device=device)
                h_c = torch.arange(H_m, device=device).repeat_interleave(W_m) + cursor
                w_c = torch.arange(W_m, device=device).repeat(H_m) + cursor
                chunks_emb.append(toks.to(dtype))
                chunks_pos.append(torch.stack([t_c, h_c, w_c], dim=0))
                chunks_val.append(torch.ones(L_im, dtype=torch.bool, device=device))
                gid = next_group_id if use_bidir else 0
                chunks_bidir.append(torch.full((L_im,), gid, dtype=torch.long, device=device))
                if tgt_b is not None:
                    chunks_tgt.append(torch.full((L_im,), -100, dtype=torch.long, device=device))
                cursor += max(H_m, W_m)
                next_group_id += 1

            def _append_video(toks: Tensor, F_m: int, H_m: int, W_m: int) -> None:
                nonlocal cursor, next_group_id
                L_v = toks.shape[0]
                per_frame = H_m * W_m
                t_c = torch.arange(F_m, device=device).repeat_interleave(per_frame) + cursor
                h_f = torch.arange(H_m, device=device).repeat_interleave(W_m) + cursor
                w_f = torch.arange(W_m, device=device).repeat(H_m) + cursor
                h_c = h_f.repeat(F_m)
                w_c = w_f.repeat(F_m)
                chunks_emb.append(toks.to(dtype))
                chunks_pos.append(torch.stack([t_c, h_c, w_c], dim=0))
                chunks_val.append(torch.ones(L_v, dtype=torch.bool, device=device))
                if use_bidir:
                    frame_gids = (
                        torch.arange(F_m, device=device).repeat_interleave(per_frame)
                        + next_group_id
                    )
                    chunks_bidir.append(frame_gids)
                    next_group_id += F_m
                else:
                    chunks_bidir.append(torch.zeros(L_v, dtype=torch.long, device=device))
                if tgt_b is not None:
                    chunks_tgt.append(torch.full((L_v,), -100, dtype=torch.long, device=device))
                cursor += max(F_m, H_m, W_m)

            def _append_audio(toks: Tensor) -> None:
                nonlocal cursor
                L_a = toks.shape[0]
                p = torch.arange(cursor, cursor + L_a, dtype=torch.long, device=device)
                chunks_emb.append(toks.to(dtype))
                chunks_pos.append(torch.stack([p, p, p], dim=0))
                chunks_val.append(torch.ones(L_a, dtype=torch.bool, device=device))
                chunks_bidir.append(torch.zeros(L_a, dtype=torch.long, device=device))
                if tgt_b is not None:
                    chunks_tgt.append(torch.full((L_a,), -100, dtype=torch.long, device=device))
                cursor += L_a

            # Check if placeholders exist in this sample's valid tokens
            has_img_ph = bool(((ids_b == sp.image_pad_id) & mask_b).any().item())
            has_vid_ph = bool(((ids_b == sp.video_pad_id) & mask_b).any().item())
            has_aud_ph = bool(((ids_b == sp.audio_pad_id) & mask_b).any().item())

            # Any media without placeholders is cleanly prepended before text
            if not has_img_ph:
                for toks, hm, wm in enc_imgs:
                    _append_image(toks, hm, wm)
                img_ptr = len(enc_imgs)
            if not has_vid_ph:
                for toks, fm, hm, wm in enc_vids:
                    _append_video(toks, fm, hm, wm)
                vid_ptr = len(enc_vids)
            if not has_aud_ph:
                for toks in enc_auds:
                    _append_audio(toks)
                aud_ptr = len(enc_auds)

            # Walk text tokens, replacing contiguous placeholder runs in-place
            t_idx = 0
            while t_idx < T:
                tok_id = int(ids_b[t_idx].item())
                is_val = bool(mask_b[t_idx].item())

                if is_val and tok_id == sp.image_pad_id and img_ptr < len(enc_imgs):
                    # Consume entire contiguous run of image_pad_id tokens
                    while t_idx < T and bool(mask_b[t_idx].item()) and int(ids_b[t_idx].item()) == sp.image_pad_id:
                        t_idx += 1
                    toks, hm, wm = enc_imgs[img_ptr]
                    _append_image(toks, hm, wm)
                    img_ptr += 1
                elif is_val and tok_id == sp.video_pad_id and vid_ptr < len(enc_vids):
                    while t_idx < T and bool(mask_b[t_idx].item()) and int(ids_b[t_idx].item()) == sp.video_pad_id:
                        t_idx += 1
                    toks, fm, hm, wm = enc_vids[vid_ptr]
                    _append_video(toks, fm, hm, wm)
                    vid_ptr += 1
                elif is_val and tok_id == sp.audio_pad_id and aud_ptr < len(enc_auds):
                    while t_idx < T and bool(mask_b[t_idx].item()) and int(ids_b[t_idx].item()) == sp.audio_pad_id:
                        t_idx += 1
                    _append_audio(enc_auds[aud_ptr])
                    aud_ptr += 1
                else:
                    # Collect contiguous non-placeholder run
                    run_start = t_idx
                    t_idx += 1
                    while t_idx < T:
                        tid = int(ids_b[t_idx].item())
                        iv = bool(mask_b[t_idx].item())
                        if iv and (
                            (tid == sp.image_pad_id and img_ptr < len(enc_imgs))
                            or (tid == sp.video_pad_id and vid_ptr < len(enc_vids))
                            or (tid == sp.audio_pad_id and aud_ptr < len(enc_auds))
                        ):
                            break
                        t_idx += 1
                    run_emb = emb_b[run_start:t_idx]
                    run_val = mask_b[run_start:t_idx]
                    rel = (run_val.long().cumsum(dim=0) - 1).clamp(min=0) + cursor
                    rel = rel.masked_fill(~run_val, 0)
                    cursor += int(run_val.long().sum().item())
                    chunks_emb.append(run_emb)
                    chunks_pos.append(torch.stack([rel, rel, rel], dim=0))
                    chunks_val.append(run_val)
                    chunks_bidir.append(torch.zeros(t_idx - run_start, dtype=torch.long, device=device))
                    if tgt_b is not None:
                        chunks_tgt.append(tgt_b[run_start:t_idx])

            sample_embeds.append(torch.cat(chunks_emb, dim=0))
            sample_pos3d.append(torch.cat(chunks_pos, dim=1))
            sample_valid.append(torch.cat(chunks_val, dim=0))
            sample_bidir.append(torch.cat(chunks_bidir, dim=0))
            sample_targets.append(torch.cat(chunks_tgt, dim=0) if tgt_b is not None else None)
            next_cursors.append(cursor)

        # Right-pad heterogeneous samples to common max length in batch
        max_len = max(e.shape[0] for e in sample_embeds)
        out_embeds = torch.zeros((B, max_len, D), dtype=dtype, device=device)
        out_pos3d = torch.zeros((B, 3, max_len), dtype=torch.long, device=device)
        out_valid = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        out_bidir = torch.zeros((B, max_len), dtype=torch.long, device=device)
        out_targets = (
            torch.full((B, max_len), -100, dtype=torch.long, device=device)
            if targets is not None
            else None
        )

        for b in range(B):
            L_b = sample_embeds[b].shape[0]
            out_embeds[b, :L_b] = sample_embeds[b]
            out_pos3d[b, :, :L_b] = sample_pos3d[b]
            out_valid[b, :L_b] = sample_valid[b]
            out_bidir[b, :L_b] = sample_bidir[b]
            if out_targets is not None and sample_targets[b] is not None:
                out_targets[b, :L_b] = sample_targets[b]

        return MultimodalBatch(
            inputs_embeds=out_embeds,
            position_ids_3d=out_pos3d,
            attention_mask=out_valid,
            bidir_group_ids=out_bidir,
            targets=out_targets,
            next_pos_cursor=torch.tensor(next_cursors, dtype=torch.long, device=device),
        )
