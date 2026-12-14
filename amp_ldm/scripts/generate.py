"""
amp_ldm/scripts/generate.py
============================
Peptide generation + evaluation using a trained AMP-LDM model.

Modes:
  de_novo   – generate entirely new sequences from latent noise
  analog    – refine a seed sequence while guiding toward target properties

Usage examples
--------------
De-novo generation of 100 potent AMPs (low MIC):
    python -m amp_ldm.scripts.generate de_novo \
        --ckpt   checkpoints/diff/diff_best.pt \
        --n      100  \
        --amp    1.0  \
        --mic    0.0  \
        --length 20   \
        --out    results/denovo_amps.csv

Analog refinement of a seed sequence:
    python -m amp_ldm.scripts.generate analog \
        --ckpt   checkpoints/diff/diff_best.pt \
        --seeds  data/seed_sequences.txt \
        --amp    1.0  --mic  0.1 \
        --noise  0.4  \
        --out    results/analogs.csv

Sweep over MIC targets:
    python -m amp_ldm.scripts.generate sweep_mic \
        --ckpt  checkpoints/diff/diff_best.pt \
        --n     50  \
        --out   results/mic_sweep.csv
"""

from __future__ import annotations
import argparse
import csv
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from amp_ldm.models.amp_ldm import AMPLDM
from amp_ldm.config import AMPLDMConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_diversity(sequences: List[str]) -> float:
    """
    Average pairwise Hamming distance (normalised) as a proxy for diversity.
    Operates on up to 500 sequences to keep it fast.
    """
    seqs = sequences[:500]
    n = len(seqs)
    if n < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = seqs[i], seqs[j]
            L = max(len(a), len(b))
            if L == 0:
                continue
            hamming = sum(ca != cb for ca, cb in zip(a.ljust(L), b.ljust(L)))
            total += hamming / L
            count += 1
    return total / count if count else 0.0


def compute_sequence_stats(sequences: List[str]) -> dict:
    """Basic statistics on generated sequences."""
    lengths = [len(s) for s in sequences]
    unique  = len(set(sequences))

    # Amino acid composition
    aa_counts: dict = {}
    total_aa = 0
    for s in sequences:
        for aa in s:
            aa_counts[aa] = aa_counts.get(aa, 0) + 1
            total_aa += 1

    # Cationic residue fraction (K, R, H) – proxy for AMP-likeness
    cationic = sum(aa_counts.get(aa, 0) for aa in "KRH") / max(1, total_aa)
    # Hydrophobic fraction (A, V, I, L, M, F, W, P)
    hydrophobic = sum(aa_counts.get(aa, 0) for aa in "AVILMFWP") / max(1, total_aa)

    return {
        "n_generated":    len(sequences),
        "n_unique":       unique,
        "uniqueness":     unique / max(1, len(sequences)),
        "mean_length":    sum(lengths) / max(1, len(lengths)),
        "min_length":     min(lengths) if lengths else 0,
        "max_length":     max(lengths) if lengths else 0,
        "cationic_frac":  round(cationic, 4),
        "hydrophobic_frac": round(hydrophobic, 4),
        "diversity":      round(compute_diversity(sequences), 4),
    }


def predict_amp_mic(model: AMPLDM, sequences: List[str], device, batch_size: int = 64):
    """
    Use the model's dual predictor to score generated sequences.
    Returns lists of (amp_prob, mic_pred_norm).
    """
    cfg = model.cfg
    L   = cfg.ae.max_seq_len

    from amp_ldm.data.dataset import seq_to_tensor, attention_mask as make_mask, clean_sequence

    amp_probs = []
    mic_preds = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i:i + batch_size]
            cleaned    = [clean_sequence(s, L) or "A" for s in batch_seqs]

            esm_h, _   = model.esm_encoder.embed_sequences(cleaned, max_length=L + 2)
            esm_h      = esm_h[:, :L, :]

            masks = torch.stack(
                [make_mask(len(s), L) for s in cleaned]
            ).to(device)

            z, _, _    = model.latent_ae.encode(esm_h, masks)
            # The predictor is retrained during Phase 2 on z0_pred, which lives in the
            # diffusion's scaled space -- so a freshly encoded latent has to be scaled the
            # same way before it is scored. Without this the predictor sees inputs
            # latent_scale-times too small and its outputs are meaningless.
            z = z * cfg.diffusion.latent_scale
            preds       = model.predictor(z, masks)

            amp_probs.extend(
                torch.sigmoid(preds["amp_logit"]).squeeze(-1).cpu().tolist()
            )
            mic_raw = preds["mic_pred"].squeeze(-1).cpu().tolist()
            mic_preds.extend(mic_raw)

    # Denormalise MIC to log10 μg/mL
    mic_min = cfg.denoiser.mic_min
    mic_max = cfg.denoiser.mic_max
    mic_log10 = [v * (mic_max - mic_min) + mic_min for v in mic_preds]

    return amp_probs, mic_log10


def save_results(sequences: List[str], amp_probs, mic_preds, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "length", "amp_prob", "mic_log10"])
        for seq, ap, mp in zip(sequences, amp_probs, mic_preds):
            writer.writerow([seq, len(seq), round(ap, 4), round(mp, 4)])
    log.info(f"Saved {len(sequences)} sequences → {out_path}")


# ---------------------------------------------------------------------------
# Generation modes
# ---------------------------------------------------------------------------

def run_de_novo(args, model: AMPLDM, device):
    log.info(
        f"De-novo generation | n={args.n} amp={args.amp} "
        f"mic={args.mic} length={args.min_length}-{args.max_length} init_std={args.init_std}"
    )
    sequences = model.generate(
        n_samples       = args.n,
        target_amp      = args.amp,
        target_mic_norm = args.mic,
        min_length      = args.min_length,
        max_length      = args.max_length,
        sampler         = args.sampler,
        amp_cfg_scale   = args.amp_cfg,
        mic_cfg_scale   = args.mic_cfg,
        amp_grad_scale  = args.amp_grad,
        mic_grad_scale  = args.mic_grad,
        init_std        = args.init_std,
        device          = device,
    )
    return sequences


def run_analog(args, model: AMPLDM, device):
    seeds = []
    if args.seeds:
        with open(args.seeds) as f:
            seeds = [line.strip() for line in f if line.strip()]
    if not seeds:
        raise ValueError("Provide --seeds with a file of seed sequences for analog mode")

    import random; random.seed(args.seed)
    # Repeat seeds to reach n_samples
    seeds = (seeds * ((args.n // len(seeds)) + 1))[:args.n]

    log.info(
        f"Analog generation | n={args.n} seeds={len(set(seeds))} "
        f"noise={args.noise} amp={args.amp} mic={args.mic}"
    )
    sequences = model.generate(
        n_samples        = args.n,
        target_amp       = args.amp,
        target_mic_norm  = args.mic,
        min_length       = args.min_length,
        max_length       = args.max_length,
        sampler          = args.sampler,
        amp_cfg_scale    = args.amp_cfg,
        mic_cfg_scale    = args.mic_cfg,
        amp_grad_scale   = args.amp_grad,
        mic_grad_scale   = args.mic_grad,
        seed_sequences   = seeds,
        noise_fraction   = args.noise,
        device           = device,
    )
    return sequences


def run_sweep_mic(args, model: AMPLDM, device):
    """Generate sequences across a range of MIC targets."""
    import numpy as np
    targets = np.linspace(0.0, 1.0, 11)    # 0.0 → most potent, 1.0 → least
    all_seqs = []
    all_amp  = []
    all_mic  = []
    all_tgt  = []

    for t in targets:
        seqs = model.generate(
            n_samples       = args.n,
            target_amp      = args.amp,
            target_mic_norm = float(t),
            min_length      = args.min_length,
            max_length      = args.max_length,
            sampler         = args.sampler,
            device          = device,
        )
        ap, mp = predict_amp_mic(model, seqs, device)
        all_seqs.extend(seqs)
        all_amp.extend(ap)
        all_mic.extend(mp)
        all_tgt.extend([float(t)] * len(seqs))
        log.info(f"MIC target={t:.1f} → mean_amp={sum(ap)/len(ap):.3f} mean_mic={sum(mp)/len(mp):.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "mic_target_norm", "amp_prob", "mic_pred_log10"])
        for seq, tgt, ap, mp in zip(all_seqs, all_tgt, all_amp, all_mic):
            writer.writerow([seq, round(tgt, 2), round(ap, 4), round(mp, 4)])
    log.info(f"Sweep saved → {args.out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="AMP-LDM Generation")
    sub = p.add_subparsers(dest="cmd")

    common = dict(
        ckpt=("--ckpt", dict(required=True, help="Model checkpoint")),
        amp_pretrain=("--amp_pretrain", dict(default=None,
            help="Path to pretrained AMP classifier state-dict "
                 "(e.g. model_B_fixed_same_eval/amp_classifier_modelB_final.pt)")),
        mic_pretrain=("--mic_pretrain", dict(default=None,
            help="Path to pretrained MIC regressor state-dict "
                 "(e.g. model_mic_regression/mic_regressor_best.pt)")),
        n=("--n", dict(type=int, default=1000)),
        amp=("--amp", dict(type=float, default=1.0, help="AMP condition (0=non-AMP, 1=AMP)")),
        mic=("--mic", dict(type=float, default=0.0, help="Normalised MIC target [0,1]")),
        min_length=("--min_length", dict(type=int, default=5,  help="Minimum peptide length")),
        max_length=("--max_length", dict(type=int, default=25, help="Maximum peptide length")),
        sampler=("--sampler", dict(default="ddim", choices=["ddim", "ddpm"])),
        amp_cfg=("--amp_cfg", dict(type=float, default=3.0)),
        mic_cfg=("--mic_cfg", dict(type=float, default=2.0)),
        amp_grad=("--amp_grad", dict(type=float, default=0.5)),
        mic_grad=("--mic_grad", dict(type=float, default=0.3)),
        out=("--out", dict(default="results/generated.csv")),
        device=("--device", dict(default="cuda" if torch.cuda.is_available() else "cpu")),
        seed=("--seed", dict(type=int, default=42)),
        init_std=("--init_std", dict(type=float, default=1.0,
            help="Std of the de-novo start distribution. 1.0 assumes unit-variance latents; "
                 "set to the measured latent std to probe a latent-scale mismatch.")),
    )

    def add_common(parser, *keys):
        for k in keys:
            flag, kwargs = common[k]
            parser.add_argument(flag, **kwargs)

    # de_novo
    dn = sub.add_parser("de_novo")
    add_common(dn, "ckpt", "n", "amp", "mic", "min_length", "max_length", "sampler",
               "amp_cfg", "mic_cfg", "amp_grad", "mic_grad", "out", "device", "seed",
               "amp_pretrain", "mic_pretrain", "init_std")

    # analog
    an = sub.add_parser("analog")
    add_common(an, "ckpt", "n", "amp", "mic", "min_length", "max_length", "sampler",
               "amp_cfg", "mic_cfg", "amp_grad", "mic_grad", "out", "device", "seed",
               "amp_pretrain", "mic_pretrain")
    an.add_argument("--seeds", required=True, help="File with seed sequences (one per line)")
    an.add_argument("--noise", type=float, default=0.4, help="Noise fraction for analog mode")

    # sweep_mic
    sw = sub.add_parser("sweep_mic")
    add_common(sw, "ckpt", "n", "amp", "min_length", "max_length", "sampler", "out", "device", "seed",
               "amp_pretrain", "mic_pretrain")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.cmd:
        print("Usage: generate.py {de_novo|analog|sweep_mic} [options]")
        sys.exit(1)
    device = torch.device(args.device)

    log.info(f"Loading model from {args.ckpt}")
    model = AMPLDM.load(args.ckpt, device=args.device).to(device)
    model.eval()

    if args.amp_pretrain or args.mic_pretrain:
        amp_ckpt = args.amp_pretrain or "model_B_fixed_same_eval/amp_classifier_modelB_final.pt"
        mic_ckpt = args.mic_pretrain or "model_mic_regression/mic_regressor_best.pt"
        model.load_external_guidance(amp_ckpt, mic_ckpt, device=device)

    torch.manual_seed(args.seed)

    if args.cmd == "de_novo":
        seqs = run_de_novo(args, model, device)
    elif args.cmd == "analog":
        seqs = run_analog(args, model, device)
    elif args.cmd == "sweep_mic":
        run_sweep_mic(args, model, device)
        sys.exit(0)
    else:
        print("Usage: generate.py {de_novo|analog|sweep_mic} [options]")
        sys.exit(1)

    # Score and save
    log.info("Scoring generated sequences …")
    amp_probs, mic_preds = predict_amp_mic(model, seqs, device)

    stats = compute_sequence_stats(seqs)
    log.info("=== Generation Statistics ===")
    for k, v in stats.items():
        log.info(f"  {k:25s}: {v}")
    log.info(f"  mean AMP prob   : {sum(amp_probs)/max(1,len(amp_probs)):.4f}")
    log.info(f"  mean MIC log10  : {sum(mic_preds)/max(1,len(mic_preds)):.4f}")

    save_results(seqs, amp_probs, mic_preds, args.out)
