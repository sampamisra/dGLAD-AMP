"""
Factorial control-surface ablation: are the two guidance channels independent?
==============================================================================

Why this script exists
----------------------
`ablation_control_surface.py` runs two SEPARATE single-factor sweeps and then
reports an "E3 axis specificity" table by pooling them. That pooling is invalid:
amp_cfg varies only inside E1's companion sweep (at a fixed mic_cfg) and mic_cfg
varies only inside E1 (at a fixed amp_cfg), so the two factors are confounded
with the experiment they came from. Only one cell of the implied grid is shared,
and the pooled correlation is dominated by the between-experiment contrast
rather than by the factor it is attributed to.

This script generates the FULL factorial instead:

    amp_cfg  x  mic_cfg  x  mic_target

Every combination is populated with the same number of samples and the same
seeds, so

  * the main effect of amp_cfg can be read at each fixed mic_cfg,
  * the main effect of mic_cfg can be read at each fixed amp_cfg,
  * and the interaction (does one channel's effect depend on the other's
    strength?) is estimable, which is the claim that "the control surface is
    factorised" actually requires.

Composition of the two conditional directions is selected by the environment
variable AMP_LDM_CFG_COMPOSE, read inside denoiser.py:

    product   the original 4-pass decomposition, whose coefficient on the AMP
              direction is w_a * (1 - w_m): zero at w_m = 1, negative above it.
    additive  each direction applied with its own strength, cross term dropped.

Gradient guidance is OFF throughout (amp_grad = mic_grad = 0), so every effect
is attributable to the CFG channel alone.

Two traps in the codebase, both worked around here:
  1. AMPLDM.generate() uses `amp_cfg_scale or g.amp_cfg_scale`, so passing 0.0
     silently falls back to the default. We set the values on cfg.guidance and
     pass None.
  2. run_sweep_mic in generate.py scores with the model's own heads, which is
     circular. We write sequences only; scoring is a separate step against
     amPEPpy / MACREL.

Usage
-----
    set AMP_LDM_CFG_COMPOSE=additive
    python ablation_factorial.py --ckpt checkpoints/diff_scaled/diff_final.pt \
        --n 80 --seeds 3 --out_dir results/ablation_factorial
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from amp_ldm.models.amp_ldm import AMPLDM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("factorial")


# --------------------------------------------------------------------------
# The grid. Fully crossed: every (amp_cfg, mic_cfg, mic_target) is generated.
#
# amp_cfg 0 and mic_cfg 0 are the per-axis null controls and must stay in the
# grid: they are what makes the "does nothing when not applied" test possible
# at every level of the other factor, not just at one.
# --------------------------------------------------------------------------

AMP_CFG_LEVELS = [0.0, 1.0, 3.0]
MIC_CFG_LEVELS = [0.0, 1.0, 2.0, 4.0]
MIC_TARGETS    = [0.0, 0.5, 1.0]        # 0 = most potent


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
    ap.add_argument("--n", type=int, default=80, help="samples per grid cell per seed")
    ap.add_argument("--out_dir", default="results/ablation_factorial")
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--min_length", type=int, default=5)
    ap.add_argument("--max_length", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3, help="independent repeats")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify plumbing")
    args = ap.parse_args()

    compose = os.environ.get("AMP_LDM_CFG_COMPOSE", "product").lower()
    log.info(f"AMP_LDM_CFG_COMPOSE = {compose}")

    device = torch.device(args.device)
    log.info(f"Loading {args.ckpt}")
    model = AMPLDM.load(args.ckpt, device=args.device).to(device)
    model.eval()

    ls = model.cfg.diffusion.latent_scale
    log.info(f"checkpoint latent_scale = {ls:.4f}  "
             "(1.0 would mean the unscaled/broken model)")

    n        = 8 if args.smoke else args.n
    seeds    = [0] if args.smoke else list(range(args.seeds))
    amp_cfgs = [0.0, 3.0] if args.smoke else AMP_CFG_LEVELS
    mic_cfgs = [0.0, 2.0] if args.smoke else MIC_CFG_LEVELS
    mic_tgts = [0.0, 1.0] if args.smoke else MIC_TARGETS

    n_cells = len(amp_cfgs) * len(mic_cfgs) * len(mic_tgts) * len(seeds)
    log.info(f"grid: {len(amp_cfgs)} amp_cfg x {len(mic_cfgs)} mic_cfg x "
             f"{len(mic_tgts)} target x {len(seeds)} seeds = {n_cells} cells, "
             f"{n_cells * n} sequences")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    done = 0

    for seed in seeds:
        for amp_cfg in amp_cfgs:
            for mic_cfg in mic_cfgs:
                for tgt in mic_tgts:
                    # Seed depends on the repeat only, not on the cell, so the
                    # same noise draw is reused across cells within a seed and
                    # differences are attributable to guidance, not to noise.
                    seqs = generate_block(
                        model, n, 1.0, tgt, amp_cfg, mic_cfg,
                        args.sampler, args.min_length, args.max_length, device,
                        seed=3000 + seed,
                    )
                    for s in seqs:
                        rows.append(dict(
                            experiment="FACT", compose=compose, seed=seed,
                            amp_cfg=amp_cfg, mic_cfg=mic_cfg,
                            mic_target=tgt, amp_target=1.0, sequence=s,
                        ))
                    done += 1
                    log.info(f"[{done}/{n_cells}] seed={seed} amp_cfg={amp_cfg} "
                             f"mic_cfg={mic_cfg} target={tgt} -> {len(seqs)} seqs "
                             f"({time.time()-t0:.0f}s elapsed)")

    out = out_dir / ("factorial_sequences_smoke.csv" if args.smoke
                     else "factorial_sequences.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_empty = sum(1 for r in rows if not r["sequence"])
    log.info(f"wrote {len(rows)} rows -> {out}   (empty sequences: {n_empty})")
    log.info("next: score with amPEPpy/MACREL, then analyse the factorial")


if __name__ == "__main__":
    main()
