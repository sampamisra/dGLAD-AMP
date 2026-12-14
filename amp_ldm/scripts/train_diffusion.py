"""
amp_ldm/scripts/train_diffusion.py
====================================
Phase 2: Encode the dataset to latents, then train the Conditional Denoiser.

Step A — Pre-encode (run once, fast):
    python -m amp_ldm.scripts.train_diffusion encode \
        --ae_ckpt checkpoints/ae/ae_best.pt \
        --out_dir  data/latents/

Step B — Train diffusion model:
    python -m amp_ldm.scripts.train_diffusion train \
        --ae_ckpt        checkpoints/ae/ae_best.pt \
        --latent_train   data/latents/train.npz    \
        --latent_val     data/latents/val.npz      \
        --save_dir       checkpoints/diff/         \
        --epochs 200  --batch_size 32  --lr 1e-4
"""

from __future__ import annotations
import argparse
import csv
import logging
import numpy as np
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from amp_ldm.config import AMPLDMConfig
from amp_ldm.models.amp_ldm import AMPLDM
from amp_ldm.data.dataset import (
    MICDataset, AMPDataset, UniProtDataset,
    build_diff_dataloader,
    seq_to_tensor, attention_mask as make_attn_mask,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Step A: Encode all sequences to latents and save as .npz
# ═══════════════════════════════════════════════════════════════════════════

def encode_dataset(args):
    """
    Load AE checkpoint, encode all training sequences, save latents.
    This only runs once and avoids re-encoding every epoch.
    """
    log.info(f"Loading model from {args.ae_ckpt}")
    model = AMPLDM.load(args.ae_ckpt, device=args.device)
    model.eval().to(args.device)

    cfg  = model.cfg
    L    = cfg.ae.max_seq_len

    for split in ["train", "val"]:
        records = []

        if split == "train":
            # MIC data
            mic_ds = MICDataset(
                args.mic_data, L,
                cfg.denoiser.mic_min, cfg.denoiser.mic_max
            )
            for item in mic_ds:
                records.append(item)
            # AMP data
            amp_ds = AMPDataset(args.amp_pos, args.amp_neg, L)
            for item in amp_ds:
                records.append(item)
            # UniProt train
            uni_ds = UniProtDataset(args.uni_train, L)
            for item in uni_ds:
                records.append(item)
        else:
            uni_ds = UniProtDataset(args.uni_val, L)
            for item in uni_ds:
                records.append(item)

        log.info(f"[{split}] Encoding {len(records)} sequences …")
        _encode_and_save(model, records, L, args.out_dir, split, args.batch_size, args.device)

    log.info("Encoding complete.")


def _encode_and_save(model, records, L, out_dir, split, batch_size, device):
    os.makedirs(out_dir, exist_ok=True)

    all_z    = []
    all_mask = []
    all_amp  = []
    all_amk  = []
    all_mic  = []
    all_mik  = []

    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        seqs  = [r["sequence"] for r in batch]
        masks = torch.stack([r["attn_mask"] for r in batch])

        esm_h, _ = model.esm_encoder.embed_sequences(
            seqs, max_length=L + 2
        )
        esm_h = esm_h[:, :L, :]
        masks = masks.to(device)
        mu, _ = model.latent_ae.encoder(esm_h, masks)   # [B, L, D]

        all_z.append(mu.detach().cpu().numpy())
        all_mask.append(masks.cpu().numpy())
        all_amp.append(np.array([r["amp_label"].item() for r in batch]))
        all_amk.append(np.array([r["amp_known"].item() for r in batch]))
        all_mic.append(np.array([r["mic_value"].item() for r in batch]))
        all_mik.append(np.array([r["mic_known"].item() for r in batch]))

        if (i // batch_size) % 50 == 0:
            log.info(f"  Encoded {i}/{len(records)}")

    out_path = os.path.join(out_dir, f"{split}.npz")
    np.savez_compressed(
        out_path,
        z         = np.concatenate(all_z),
        attn_mask = np.concatenate(all_mask),
        amp_label = np.concatenate(all_amp),
        amp_known = np.concatenate(all_amk).astype(bool),
        mic_value = np.concatenate(all_mic),
        mic_known = np.concatenate(all_mik).astype(bool),
    )
    log.info(f"Saved {split} latents → {out_path} ({len(records)} samples)")


# ═══════════════════════════════════════════════════════════════════════════
# Step B: Train denoiser + predictor on pre-encoded latents
# ═══════════════════════════════════════════════════════════════════════════

def train_diffusion(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    log.info(f"Loading AE checkpoint from {args.ae_ckpt}")
    model = AMPLDM.load(args.ae_ckpt, device=args.device)
    model.to(device)

    cfg = model.cfg
    cfg.training.diff_batch_size = args.batch_size
    cfg.training.diff_epochs     = args.epochs
    cfg.training.diff_lr         = args.lr
    if args.latent_scale is not None:
        cfg.diffusion.latent_scale = args.latent_scale
    log.info(f"Latent scale: {cfg.diffusion.latent_scale:.4f} "
             f"(latents enter diffusion multiplied by this)")

    # ── Freeze AE + ESM; only train denoiser + predictor ─────────────
    for param in model.esm_encoder.parameters():
        param.requires_grad = False
    for param in model.latent_ae.parameters():
        param.requires_grad = False

    params = (
        list(model.denoiser.parameters())
        + list(model.predictor.parameters())
    )
    log.info(f"Trainable params (denoiser+predictor): {sum(p.numel() for p in params):,}")

    # ── Data ────────────────────────────────────────────────────────────
    train_loader = build_diff_dataloader(args.latent_train, model.cfg, split="train")
    val_loader   = build_diff_dataloader(args.latent_val,   model.cfg, split="val")

    total_steps = len(train_loader) * args.epochs

    opt = AdamW(params, lr=args.lr, weight_decay=cfg.training.diff_weight_decay)
    sched = CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.training.fp16)

    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, "diff_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "step", "loss", "diff_loss", "pred_amp", "pred_mic", "val_loss"]
        )

    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Ensure AE stays frozen
        model.latent_ae.eval()
        model.esm_encoder.eval()

        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=cfg.training.fp16):
                out = model.diffusion_step(batch, step=global_step)
                loss = out["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, cfg.training.diff_grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % cfg.training.log_every == 0:
                log.info(
                    f"[Diff] E{epoch} step {global_step:6d} | "
                    f"loss={loss.item():.4f} "
                    f"diff={out['diff_loss']:.4f} "
                    f"amp={out['pred_amp']:.4f} "
                    f"mic={out['pred_mic']:.4f}"
                )

        # ── Validation ───────────────────────────────────────────────────
        val_loss = evaluate_diff(model, val_loader, device, cfg.training.fp16, global_step)
        epoch_mean = epoch_loss / max(1, len(train_loader))
        elapsed = time.time() - t0

        log.info(
            f"[Diff] Epoch {epoch}/{args.epochs} | "
            f"train={epoch_mean:.4f} | val={val_loss:.4f} | {elapsed:.1f}s"
        )

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, global_step, epoch_mean,
                 out["diff_loss"], out["pred_amp"], out["pred_mic"], val_loss]
            )

        if val_loss < best_val:
            best_val = val_loss
            model.save(os.path.join(args.save_dir, "diff_best.pt"))
            log.info(f"  → New best val loss: {best_val:.4f}")

        if epoch % 10 == 0:
            model.save(os.path.join(args.save_dir, f"diff_ep{epoch}.pt"))

    model.save(os.path.join(args.save_dir, "diff_final.pt"))
    log.info("Phase 2 complete.")


def evaluate_diff(model, loader, device, fp16, global_step, max_batches=50):
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            with torch.amp.autocast("cuda", enabled=fp16):
                out = model.diffusion_step(batch, step=global_step)
            total += out["loss"].item()
            n += 1
    model.train()
    return total / max(1, n)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Phase 2: Latent Diffusion")
    sub = p.add_subparsers(dest="cmd")

    # ── encode ──────────────────────────────────────────────────────────
    enc = sub.add_parser("encode", help="Encode sequences to latents")
    enc.add_argument("--ae_ckpt",    required=True)
    enc.add_argument("--mic_data",   default="data/mic_data.csv")
    enc.add_argument("--amp_pos",    default="data/unlabelled_positive.csv")
    enc.add_argument("--amp_neg",    default="data/unlabelled_negative.csv")
    enc.add_argument("--uni_train",  default="data/Uniprot_0_25_train.csv")
    enc.add_argument("--uni_val",    default="data/Uniprot_0_25_val.csv")
    enc.add_argument("--out_dir",    default="data/latents")
    enc.add_argument("--batch_size", type=int, default=64)
    enc.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")

    # ── train ────────────────────────────────────────────────────────────
    tr = sub.add_parser("train", help="Train denoiser on pre-encoded latents")
    tr.add_argument("--ae_ckpt",       required=True)
    tr.add_argument("--latent_train",  default="data/latents/train.npz")
    tr.add_argument("--latent_val",    default="data/latents/val.npz")
    tr.add_argument("--save_dir",      default="checkpoints/diff")
    tr.add_argument("--epochs",        type=int,   default=200)
    tr.add_argument("--batch_size",    type=int,   default=32)
    tr.add_argument("--lr",            type=float, default=1e-4)
    tr.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    tr.add_argument("--seed",          type=int,   default=42)
    tr.add_argument("--latent_scale",  type=float, default=None,
                    help="Multiply latents by this so the denoiser works in unit-variance "
                         "space. Run scripts/compute_latent_scale.py to get the value. "
                         "Stored in the checkpoint and reapplied at generation time.")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.cmd == "encode":
        encode_dataset(args)
    elif args.cmd == "train":
        train_diffusion(args)
    else:
        print("Usage: train_diffusion.py {encode|train} [options]")
