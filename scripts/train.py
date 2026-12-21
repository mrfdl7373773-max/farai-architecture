"""
Production Training CLI for Farai (`FaraiForCausalLM`).

Supports:
  - Single CPU/GPU, Colab T4 (`--dtype fp16` auto-enables `GradScaler`), and
    Multi-GPU via `torchrun --nproc_per_node=N scripts/train.py --distributed ddp|fsdp2`
  - Binary memmap (`.bin`/`.npy`), JSONL (`.jsonl`/`.jsonl.gz`), and Parquet
    datasets with optional exact `document_ids` Sequence Packing (`--pack`)
  - Any user tokenizer via `--tokenizer` (`byte`, `hf:<repo>`, `tiktoken:<enc>`, `spm:<path>`)
  - Full pretraining OR parameter-efficient LoRA / DoRA / 3D MoE Expert LoRA (`--lora`)
  - Optional `torch.compile` (`--compile`), EMA (`--ema`), WSD/Cosine LR schedule
  - Console, JSONL, TensorBoard, and WandB logging + rotating checkpoints + `.safetensors` export

Examples:
  # Quick local smoke run on CPU/GPU:
  python scripts/train.py --preset tiny --train-data train.bin --max-steps 50 --output-dir runs/tiny

  # Colab T4 float16 (auto GradScaler) with LoRA:
  python scripts/train.py --preset small --train-data data.jsonl --tokenizer byte \
      --dtype fp16 --pack --lora --lora-moe --max-steps 200 --output-dir runs/t4_lora

  # Multi-GPU FSDP2 with torchrun:
  torchrun --nproc_per_node=4 scripts/train.py --preset base_3b --train-data train.bin \
      --val-data val.bin --distributed fsdp2 --dtype bf16 --compile --tb-dir runs/tb
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from _cli_utils import load_cli_tokenizer
from farai import (
    BinaryTokenDataset,
    CompileConfig,
    DistributedConfig,
    FaraiConfig,
    FaraiDataCollator,
    FaraiForCausalLM,
    FaraiTrainConfig,
    FaraiTrainer,
    JSONLDataset,
    LoraConfig,
    PackedSequenceDataset,
    ParquetDataset,
    apply_lora,
    bind_special_tokens,
    build_dataloader,
    count_trainable_parameters,
    create_logger,
    destroy_distributed,
    init_distributed,
    save_lora_adapter,
)
from farai.training.distributed import is_main_process


def _build_dataset(
    path: Path,
    seq_len: int,
    tokenizer,
    eos_id: int,
    pack: bool,
    text_field: str,
    bin_dtype: str,
    pad_id: int,
):
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".bin") or suffixes.endswith(".npy"):
        return BinaryTokenDataset(path, seq_len=seq_len, dtype=bin_dtype, eos_token_id=eos_id)
    if suffixes.endswith(".parquet"):
        base = ParquetDataset(path, tokenizer=tokenizer, text_key=text_field, max_length=seq_len + 1)
    else:
        base = JSONLDataset(path, tokenizer=tokenizer, text_key=text_field, max_length=seq_len + 1)

    if pack:
        seqs = [base[i]["input_ids"] for i in range(len(base))]
        return PackedSequenceDataset(seqs, seq_len=seq_len, pad_id=pad_id, eos_id=eos_id)
    return base


def main() -> None:
    p = argparse.ArgumentParser(description="Train FaraiForCausalLM.")
    # Model & checkpoint
    p.add_argument("--preset", default="tiny", choices=("tiny", "small", "base_3b", "farai_32b_a4b", "farai_120b_a12b"))
    p.add_argument("--from-pretrained", type=Path, default=None, help="Load model weights/config from dir")
    p.add_argument("--resume", type=Path, default=None, help="Resume trainer checkpoint .pt")
    p.add_argument("--tokenizer", type=str, default=None, help="Any tokenizer spec (for JSONL/Parquet)")

    # Data
    p.add_argument("--train-data", type=Path, required=True, help="Path to .bin/.npy/.jsonl/.parquet")
    p.add_argument("--val-data", type=Path, default=None, help="Optional validation dataset")
    p.add_argument("--text-field", type=str, default="text")
    p.add_argument("--bin-dtype", choices=("uint16", "uint32", "int64"), default="uint32")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--pack", action="store_true", help="Enable block-diagonal sequence packing")
    p.add_argument("--num-workers", type=int, default=0)

    # Optimization & Precision
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--lr-schedule", choices=("cosine", "wsd", "linear", "constant"), default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ema", action="store_true")

    # Distributed & Compile
    p.add_argument("--distributed", choices=("none", "ddp", "fsdp", "fsdp2"), default="none")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="default")

    # LoRA / PEFT
    p.add_argument("--lora", action="store_true", help="Enable native LoRA fine-tuning")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dora", action="store_true")
    p.add_argument("--lora-moe", action="store_true", help="Also adapt 3D MoE experts")

    # Eval, Logging & Output
    p.add_argument("--output-dir", type=Path, default=Path("runs/farai"))
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--tb-dir", type=Path, default=None, help="TensorBoard log directory")
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dist_ctx = init_distributed() if args.distributed != "none" else None
    device = dist_ctx.device if dist_ctx is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tok = load_cli_tokenizer(args.tokenizer)

    if args.from_pretrained is not None:
        model = FaraiForCausalLM.from_pretrained(args.from_pretrained, device=device)
        cfg = model.config
    else:
        cfg = getattr(FaraiConfig, args.preset)()
        if tok is not None:
            bind_special_tokens(tok, cfg)
        model = FaraiForCausalLM(cfg).to(device)

    if args.grad_checkpointing:
        model.enable_gradient_checkpointing()

    if args.lora:
        lcfg = LoraConfig(
            r=args.lora_r,
            alpha=args.lora_alpha,
            use_dora=args.lora_dora,
            adapt_moe_experts=args.lora_moe,
        )
        apply_lora(model, lcfg)
        if is_main_process():
            stats = count_trainable_parameters(model)
            print(
                f"[LoRA] Trainable params: {stats['trainable']:,} / {stats['total']:,} "
                f"({stats['trainable_pct']:.2f}%)"
            )

    if is_main_process():
        print(model.summary())

    eos_id = cfg.special_tokens.eos_id
    train_ds = _build_dataset(
        args.train_data, args.seq_len, tok, eos_id, args.pack, args.text_field, args.bin_dtype,
        pad_id=cfg.special_tokens.pad_id,
    )
    collator = FaraiDataCollator(pad_id=cfg.special_tokens.pad_id)
    train_loader = build_dataloader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collator=collator,
        num_workers=args.num_workers,
        distributed=(args.distributed != "none"),
    )

    val_loader = None
    if args.val_data is not None:
        val_ds = _build_dataset(
            args.val_data, args.seq_len, tok, eos_id, args.pack, args.text_field, args.bin_dtype,
            pad_id=cfg.special_tokens.pad_id,
        )
        val_loader = build_dataloader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collator=collator,
            num_workers=args.num_workers,
            distributed=(args.distributed != "none"),
        )

    use_amp = args.dtype in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    train_cfg = FaraiTrainConfig(
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        lr_schedule=args.lr_schedule,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        use_ema=args.ema,
        distributed=DistributedConfig(strategy=args.distributed),
        compile_config=CompileConfig(enabled=args.compile, mode=args.compile_mode),
        grad_accum_steps=args.grad_accum,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(
        log_dir=args.output_dir,
        use_console=True,
        use_jsonl=True,
        use_tensorboard=(args.tb_dir is not None),
        tb_dir=args.tb_dir,
        use_wandb=(args.wandb_project is not None),
        wandb_project=args.wandb_project or "farai",
    )

    trainer = FaraiTrainer(model, train_cfg, logger=logger, dist_ctx=dist_ctx)
    if args.resume is not None:
        resumed_step = trainer.load_checkpoint(args.resume)
        if is_main_process():
            print(f"[Resume] Loaded checkpoint from step {resumed_step}")

    trainer.fit(
        train_loader=train_loader,
        eval_loader=val_loader,
        max_steps=args.max_steps,
        checkpoint_dir=args.output_dir / "checkpoints",
    )

    if is_main_process():
        if args.lora:
            save_lora_adapter(trainer.raw_model, args.output_dir / "lora_adapter")
            print(f"[Saved] LoRA adapter -> {args.output_dir / 'lora_adapter'}")
        else:
            trainer.raw_model.save_pretrained(args.output_dir / "final_model", safe_serialization=True)
            print(f"[Saved] Final safetensors model -> {args.output_dir / 'final_model'}")

    logger.close()
    if dist_ctx is not None:
        destroy_distributed()


if __name__ == "__main__":
    main()
