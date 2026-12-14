"""
Architecture ablation: is the control surface real and factorised?
==================================================================

Three interventions on ONE frozen checkpoint. No cross-paper comparison.

  E1  MIC dose-response   : sweep the MIC target at several mic_cfg strengths.
                            Claim predicts a monotone response that strengthens
                            with mic_cfg and vanishes at mic_cfg = 0.
  E2  AMP axis response   : sweep amp_cfg with the MIC target fixed.
  E3  Axis specificity    : E1 and E2 read on BOTH oracle axes; each knob should
                            move its own axis and leave the other within noise.

Gradient guidance is OFF throughout (amp_grad = mic_grad = 0) so that any effect
is attributable to the CFG channel alone.

NOTE on two traps in the codebase, both worked around here:
  1. AMPLDM.generate() uses `amp_cfg_scale or g.amp_cfg_scale`, so passing 0.0
     silently falls back to the default 3.0. We therefore set the values on
     cfg.guidance and pass None.
  2. run_sweep_mic in generate.py scores with the model's own heads, which is
     circular. We write sequences only; scoring is a separate step against
     amPEPpy / MACREL (see score_ablation.py).

Usage:
    python ablation_control_surface.py --ckpt checkpoints/diff_scaled/diff_final.pt \
        --n 120 --out_dir results/ablation
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from amp_ldm.models.amp_ldm import AMPLDM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ablation")


# --------------------------------------------------------------------------
# Experiment grid
# --------------------------------------------------------------------------

MIC_TARGETS = [0.0, 0.25, 0.50, 0.75, 1.0]   # 0 = most potent
MIC_CFG_LEVELS = [0.0, 1.0, 2.0, 4.0]        # 0 = no MIC guidance (control)
AMP_CFG_LEVELS = [0.0, 1.0, 3.0, 6.0]        # 0 = no AMP guidance (control)

AMP_CFG_FIXED = 3.0    # held fixed during the MIC sweep
MIC_CFG_FIXED = 2.0    # held fixed during the AMP sweep
MIC_TARGET_FIXED = 0.0


def generate_block(model, n, target_amp, target_mic, amp_cfg, mic_cfg,
                   sampler, min_len, max_len, device, seed):
    """Generate one cell of the grid with grads disabled and CFG set explicitly."""
    g = model.cfg.guidance
    g.amp_cfg_scale = float(amp_cfg)
    g.mic_cfg_scale = float(mic_cfg)
    g.amp_grad_scale = 0.0        # CFG channel in isolation
    g.mic_grad_scale = 0.0

    torch.manual_seed(seed)
    return model.generate(
        n_samples       = n,
        target_amp      = target_amp,
        target_mic_norm = target_mic,
        min_length      = min_len,
        max_length      = max_len,
        sampler         = sampler,
        amp_cfg_scale   = None,   # None -> uses the cfg.guidance values set above
        mic_cfg_scale   = None,
        amp_grad_scale  = None,
        mic_grad_scale  = None,
        device          = device,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=120, help="samples per grid cell")
    ap.add_argument("--out_dir", default="results/ablation")
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--min_length", type=int, default=5)
    ap.add_argument("--max_length", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3, help="independent repeats")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify plumbing")
    args = ap.parse_args()

    device = torch.device(args.device)
    log.info(f"Loading {args.ckpt}")
    model = AMPLDM.load(args.ckpt, device=args.device).to(device)
    model.eval()

    ls = model.cfg.diffusion.latent_scale
    log.info(f"checkpoint latent_scale = {ls:.4f}  (1.0 would mean the unscaled/broken model)")

    n = 8 if args.smoke else args.n
    seeds = [0] if args.smoke else list(range(args.seeds))
    mic_cfgs = [0.0, 2.0] if args.smoke else MIC_CFG_LEVELS
    mic_tgts = [0.0, 1.0] if args.smoke else MIC_TARGETS
    amp_cfgs = [0.0, 3.0] if args.smoke else AMP_CFG_LEVELS

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # ── E1: MIC dose-response ────────────────────────────────────────────
    for seed in seeds:
        for mic_cfg in mic_cfgs:
            for tgt in mic_tgts:
                seqs = generate_block(
                    model, n, 1.0, tgt, AMP_CFG_FIXED, mic_cfg,
                    args.sampler, args.min_length, args.max_length, device,
                    seed=1000 + seed,
                )
                for s in seqs:
                    rows.append(dict(
                        experiment="E1_mic_doseresponse", seed=seed,
                        amp_cfg=AMP_CFG_FIXED, mic_cfg=mic_cfg,
                        mic_target=tgt, amp_target=1.0, sequence=s,
                    ))
                log.info(f"[E1] seed={seed} mic_cfg={mic_cfg} target={tgt} -> {len(seqs)} seqs")

    # ── E2: AMP axis response ────────────────────────────────────────────
    for seed in seeds:
        for amp_cfg in amp_cfgs:
            seqs = generate_block(
                model, n, 1.0, MIC_TARGET_FIXED, amp_cfg, MIC_CFG_FIXED,
                args.sampler, args.min_length, args.max_length, device,
                seed=2000 + seed,
            )
            for s in seqs:
                rows.append(dict(
                    experiment="E2_amp_axis", seed=seed,
                    amp_cfg=amp_cfg, mic_cfg=MIC_CFG_FIXED,
                    mic_target=MIC_TARGET_FIXED, amp_target=1.0, sequence=s,
                ))
            log.info(f"[E2] seed={seed} amp_cfg={amp_cfg} -> {len(seqs)} seqs")

    out = out_dir / ("ablation_sequences_smoke.csv" if args.smoke else "ablation_sequences.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_empty = sum(1 for r in rows if not r["sequence"])
    log.info(f"wrote {len(rows)} rows -> {out}   (empty sequences: {n_empty})")
    log.info("next: score with amPEPpy/MACREL, then analyse_ablation.py")


if __name__ == "__main__":
    main()
