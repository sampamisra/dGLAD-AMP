"""
Measure the autoencoder's latent scale and report the factor to train the denoiser with.

A latent diffusion model assumes its input is roughly unit-variance: the forward process
drives z_T to N(0, I), and de-novo sampling starts there. If the AE's latents are much
smaller than that, the denoiser is asked to pull a faint signal out of unit noise and
de-novo sampling begins in a distribution far wider than the data manifold.

Set DiffusionConfig.latent_scale (or --latent_scale on train_diffusion.py) to the value
this prints, then retrain the denoiser. The AE is unaffected and does not need retraining.

Usage:
    python compute_latent_scale.py [--latents data/latents/train.npz]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", default="data/latents/train.npz")
    args = ap.parse_args()

    d = np.load(args.latents, allow_pickle=True)
    z, mask = d["z"], d["attn_mask"]
    valid = z[mask]                       # [n_residues, latent_dim], padding excluded

    std = float(valid.std())
    scale = 1.0 / std

    print(f"latents      : {args.latents}  {z.shape}")
    print(f"valid residues: {valid.shape[0]:,} ({mask.mean():.1%} of positions)")
    print()
    print(f"  std (all valid positions) : {std:.4f}")
    print(f"  per-dim std  mean/min/max : {valid.std(0).mean():.4f} / "
          f"{valid.std(0).min():.4f} / {valid.std(0).max():.4f}")
    print(f"  mean |per-dim mean|       : {np.abs(valid.mean(0)).mean():.4f}")
    print()
    print(f"  ==> latent_scale = {scale:.4f}")
    print()
    if abs(std - 1.0) < 0.1:
        print("Latents are already near unit variance; scaling is not needed.")
    else:
        print(f"Latents are {1 / std:.1f}x smaller than the unit noise the denoiser")
        print("separates them from. Retrain with:")
        print(f"  python amp_ldm/scripts/train_diffusion.py train "
              f"--latent_scale {scale:.4f} ...")


if __name__ == "__main__":
    main()
