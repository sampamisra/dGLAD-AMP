"""
amp_ldm/scripts/train_ae.py
============================
Phase 1: Train the ESM-based Latent Autoencoder.

Usage:
    python -m amp_ldm.scripts.train_ae \
        --mic_data    data/mic_data.csv         \
        --amp_pos     data/unlabelled_positive.csv \
        --amp_neg     data/unlabelled_negative.csv \
        --uni_train   data/Uniprot_0_25_train.csv  \
        --uni_val     data/Uniprot_0_25_val.csv    \
        --save_dir    checkpoints/ae/              \
        --epochs 60   --batch_size 64  --lr 3e-4

Outputs
-------
  checkpoints/ae/ae_best.pt     – best model
  checkpoints/ae/ae_final.pt    – final model
  checkpoints/ae/train_log.csv  – loss curves
"""

from __future__ import annotations
import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from amp_ldm.config import AMPLDMConfig
from amp_ldm.models.amp_ldm import AMPLDM
from amp_ldm.data.dataset import build_ae_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Phase 1: Train Latent AE")
    p.add_argument("--mic_data",   default="data/mic_data.csv")
    p.add_argument("--amp_pos",    default="data/unlabelled_positive.csv")
    p.add_argument("--amp_neg",    default="data/unlabelled_negative.csv")
    p.add_argument("--uni_train",  default="data/Uniprot_0_25_train.csv")
    p.add_argument("--uni_val",    default="data/Uniprot_0_25_val.csv")
    p.add_argument("--save_dir",   default="checkpoints/ae")
    p.add_argument("--epochs",     type=int,   default=60)
    p.add_argument("--batch_size", type=int,   default=64)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp16",       action="store_true", default=False)
    p.add_argument("--seed",       type=int,   default=42)
    return p.parse_args()


def train(args):
    torch.manual_seed(args.seed)

    # ── Config ─────────────────────────────────────────────────────────
    cfg = AMPLDMConfig()
    cfg.training.mic_data_path      = args.mic_data
    cfg.training.amp_pos_path       = args.amp_pos
    cfg.training.amp_neg_path       = args.amp_neg
    cfg.training.uniprot_train_path = args.uni_train
    cfg.training.uniprot_val_path   = args.uni_val
    cfg.training.ae_batch_size      = args.batch_size
    cfg.training.ae_epochs          = args.epochs
    cfg.training.ae_lr              = args.lr
    cfg.training.device             = args.device
    cfg.training.fp16               = args.fp16

    device = torch.device(args.device)

    # ── Model (only AE + ESM needed in phase 1) ─────────────────────────
    model = AMPLDM(cfg).to(device)

    # Only optimise AE + predictor (ESM is mostly frozen)
    params = (
        list(model.latent_ae.parameters())
        + list(model.predictor.parameters())
        + [p for p in model.esm_encoder.parameters() if p.requires_grad]
    )
    log.info(f"Trainable params: {sum(p.numel() for p in params):,}")

    # ── Data ────────────────────────────────────────────────────────────
    train_loader = build_ae_dataloaders(cfg, split="train")
    val_loader   = build_ae_dataloaders(cfg, split="val")
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs

    # ── Optimiser & scheduler ────────────────────────────────────────────
    opt = AdamW(params, lr=args.lr, weight_decay=cfg.training.ae_weight_decay)
    sched = OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=cfg.training.ae_warmup_steps / max(1, total_steps),
        anneal_strategy="cos",
    )

    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    # ── Log file ─────────────────────────────────────────────────────────
    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "step", "loss", "ae_recon", "ae_kl", "pred_amp", "pred_mic", "val_loss"]
        )

    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=args.fp16):
                out = model.ae_step(batch, step=global_step)
                loss = out["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, cfg.training.ae_grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % cfg.training.log_every == 0:
                log.info(
                    f"[AE] E{epoch} step {global_step:6d} | "
                    f"loss={loss.item():.4f} "
                    f"recon={out['ae_recon']:.4f} "
                    f"kl={out['ae_kl']:.4f} "
                    f"amp={out['pred_amp']:.4f} "
                    f"mic={out['pred_mic']:.4f}"
                )

        # ── Validation ───────────────────────────────────────────────────
        val_loss = evaluate_ae(model, val_loader, device, args.fp16, global_step)
        epoch_mean = epoch_loss / max(1, len(train_loader))
        elapsed = time.time() - t0
        log.info(
            f"[AE] Epoch {epoch}/{args.epochs} | "
            f"train={epoch_mean:.4f} | val={val_loss:.4f} | {elapsed:.1f}s"
        )

        # Save log row
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, global_step, epoch_mean,
                 out["ae_recon"], out["ae_kl"],
                 out["pred_amp"], out["pred_mic"], val_loss]
            )

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(os.path.join(args.save_dir, "ae_best.pt"))
            log.info(f"  → New best val loss: {best_val_loss:.4f}")

    model.save(os.path.join(args.save_dir, "ae_final.pt"))
    log.info("Phase 1 complete.")


def evaluate_ae(model, loader, device, fp16, global_step, max_batches=50):
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            with torch.amp.autocast("cuda", enabled=fp16):
                out = model.ae_step(batch, step=global_step)
            total_loss += out["loss"].item()
            n += 1
    model.train()
    return total_loss / max(1, n)


if __name__ == "__main__":
    train(parse_args())
