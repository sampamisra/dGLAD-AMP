"""
Analyse the control-surface ablation.
=====================================

Merges the external oracle scores (amPEPpy, MACREL) onto the generated grid,
adds a log10-MIC readout from the CORRECTED regressor ensemble, and tests the
three predictions the architecture claim makes.

Independence of each scorer, stated explicitly because it governs what the
numbers can support:
  amPEPpy / MACREL    fully independent -- different groups, different data,
                      no part in training or sampling here.
  log10-MIC ensemble  semi-independent -- shares MIC training data with the
                      denoiser's conditioning labels, but took no part in
                      generation (gradient guidance was off). It tests whether
                      conditioning transfers to an independently fitted model
                      of the same data, NOT external validity.

Usage:
    python analyse_ablation.py --dir results/ablation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr, mannwhitneyu

AL = list("ACDEFGHIKLMNPQRSTVWY")
A2I = {a: i for i, a in enumerate(AL, start=1)}
MAXLEN = 25


class VeltriNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(21, 128, padding_idx=0)
        self.conv = nn.Conv1d(128, 64, kernel_size=16, padding=8)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(5)
        self.lstm = nn.LSTM(64, 100, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(100, 1)

    def forward(self, x):
        x = self.emb(x).transpose(1, 2)
        x = self.pool(self.relu(self.conv(x))).transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1]).squeeze(-1)


def encode(s):
    v = [A2I[c] for c in str(s).upper() if c in A2I][:MAXLEN]
    return v + [0] * (MAXLEN - len(v))


def score_mic(seqs, model_dir: Path, device):
    """Mean log10-MIC over the 10 corrected folds."""
    X = torch.tensor(np.array([encode(s) for s in seqs], dtype=np.int64), device=device)
    preds = []
    for f in sorted(model_dir.glob("mic_regressor_true_fold*.pt")):
        ck = torch.load(f, map_location=device, weights_only=True)
        m = VeltriNet().to(device)
        m.load_state_dict(ck["state"])
        m.eval()
        # Each fold standardised the target on its own training split; undo it.
        mu, sd = float(ck["mu"]), float(ck["sd"])
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 512):
                out.append(m(X[i:i + 512]).cpu().numpy() * sd + mu)
        preds.append(np.concatenate(out))
    return np.mean(preds, axis=0)


# --------------------------------------------------------------------------

def net_charge(s):
    return sum(s.count(a) for a in "KR") - sum(s.count(a) for a in "DE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/ablation")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    d = Path(args.dir)
    root = Path(args.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    grid = pd.read_csv(d / "ablation_sequences.csv")
    scored = pd.read_csv(d / "unique_scored.csv")
    seqcol = "sequence" if "sequence" in scored.columns else scored.columns[0]

    keep = [c for c in ["macrel_amp", "macrel_hemolytic", "ampep_amp"] if c in scored.columns]
    df = grid.merge(scored[[seqcol] + keep], left_on="sequence", right_on=seqcol, how="left")

    uniq = sorted(set(df.sequence.dropna()))
    mic_map = dict(zip(uniq, score_mic(uniq, root / "model_mic_regression_true", device)))
    df["mic_pred_log10"] = df.sequence.map(mic_map)
    df["net_charge"] = df.sequence.map(net_charge)
    df["length"] = df.sequence.str.len()
    df.to_csv(d / "ablation_scored.csv", index=False)

    out = []
    P = out.append
    P("# Control-surface ablation: results\n")
    P(f"Generated from one frozen checkpoint (`checkpoints/diff_scaled/diff_final.pt`), "
      f"latent_scale 3.4833. n = {len(df)} sequences, {len(uniq)} unique. "
      f"Gradient guidance OFF throughout, so every effect is attributable to CFG.\n")

    # ───────────────── E1: MIC dose-response ─────────────────
    e1 = df[df.experiment == "E1_mic_doseresponse"]
    P("\n## E1 — Does the MIC knob produce a dose-response?\n")
    P("Spearman rho between the requested MIC target and each readout, per guidance "
      "strength. The claim predicts rho strengthening with mic_cfg and ~0 at mic_cfg = 0. "
      "For `mic_pred_log10` a POSITIVE rho is the correct direction (higher target = "
      "higher MIC = less potent); for amPEPpy activity, negative.\n")
    P("| mic_cfg | n | rho(target, log10 MIC) | p | rho(target, amPEPpy) | p | unique seqs |")
    P("|---|---|---|---|---|---|---|")
    for w, g in e1.groupby("mic_cfg"):
        r1, p1 = spearmanr(g.mic_target, g.mic_pred_log10)
        sub = g.dropna(subset=["ampep_amp"])
        r2, p2 = spearmanr(sub.mic_target, sub.ampep_amp)
        P(f"| {w:.0f} | {len(g)} | {r1:+.3f} | {p1:.2g} | {r2:+.3f} | {p2:.2g} | {g.sequence.nunique()} |")

    P("\nMean readouts per cell (amPEPpy activity / predicted log10 MIC):\n")
    P("| mic_cfg | " + " | ".join(f"target {t}" for t in sorted(e1.mic_target.unique())) + " |")
    P("|---" * (1 + e1.mic_target.nunique()) + "|")
    for w, g in e1.groupby("mic_cfg"):
        cells = []
        for t in sorted(e1.mic_target.unique()):
            c = g[g.mic_target == t]
            cells.append(f"{c.ampep_amp.mean():.3f} / {c.mic_pred_log10.mean():.2f}")
        P(f"| {w:.0f} | " + " | ".join(cells) + " |")

    # ───────────────── E2: AMP axis ─────────────────
    e2 = df[df.experiment == "E2_amp_axis"]
    P("\n## E2 — Does the AMP knob increase AMP character?\n")
    P("| amp_cfg | n | amPEPpy activity | MACREL AMP | MACREL haemolysis | log10 MIC | net charge | length | unique |")
    P("|---|---|---|---|---|---|---|---|---|")
    for w, g in e2.groupby("amp_cfg"):
        P(f"| {w:.0f} | {len(g)} | {g.ampep_amp.mean():.3f} | {g.macrel_amp.mean():.3f} | "
          f"{g.macrel_hemolytic.mean():.3f} | {g.mic_pred_log10.mean():.2f} | "
          f"{g.net_charge.mean():+.2f} | {g.length.mean():.1f} | {g.sequence.nunique()} |")

    lo = e2[e2.amp_cfg == e2.amp_cfg.min()].dropna(subset=["ampep_amp"])
    hi = e2[e2.amp_cfg == e2.amp_cfg.max()].dropna(subset=["ampep_amp"])
    u = mannwhitneyu(hi.ampep_amp, lo.ampep_amp, alternative="two-sided")
    r, _ = spearmanr(e2.dropna(subset=["ampep_amp"]).amp_cfg,
                     e2.dropna(subset=["ampep_amp"]).ampep_amp)
    P(f"\nrho(amp_cfg, amPEPpy activity) = {r:+.3f}. "
      f"amp_cfg {e2.amp_cfg.max():.0f} vs {e2.amp_cfg.min():.0f}: "
      f"Mann-Whitney p = {u.pvalue:.3g} "
      f"(means {hi.ampep_amp.mean():.3f} vs {lo.ampep_amp.mean():.3f}).")

    # ───────────────── E3: axis specificity ─────────────────
    P("\n## E3 — Axis specificity\n")
    P("Each knob should move its own axis and leave the other within noise.\n")
    e1s = e1.dropna(subset=["ampep_amp", "macrel_hemolytic"])
    e2s = e2.dropna(subset=["ampep_amp", "macrel_hemolytic"])
    rows = [
        ("mic_cfg -> log10 MIC (own)", *spearmanr(e1s.mic_cfg, e1s.mic_pred_log10)),
        ("mic_cfg -> amPEPpy activity (other)", *spearmanr(e1s.mic_cfg, e1s.ampep_amp)),
        ("mic_cfg -> MACREL haemolysis (other)", *spearmanr(e1s.mic_cfg, e1s.macrel_hemolytic)),
        ("amp_cfg -> amPEPpy activity (own)", *spearmanr(e2s.amp_cfg, e2s.ampep_amp)),
        ("amp_cfg -> log10 MIC (other)", *spearmanr(e2s.amp_cfg, e2s.mic_pred_log10)),
        ("amp_cfg -> MACREL haemolysis (other)", *spearmanr(e2s.amp_cfg, e2s.macrel_hemolytic)),
    ]
    P("| Effect | rho | p |")
    P("|---|---|---|")
    for name, r, p in rows:
        P(f"| {name} | {r:+.3f} | {p:.2g} |")

    # ───────────────── reference ─────────────────
    P("\n## Reference points\n")
    unc = e1[(e1.mic_cfg == 0) & (e1.amp_cfg == 3.0)]
    P(f"- Unconditional-equivalent cell (mic_cfg 0): amPEPpy {unc.ampep_amp.mean():.3f}, "
      f"net charge {unc.net_charge.mean():+.2f}")
    P(f"- Whole grid: amPEPpy {df.ampep_amp.mean():.3f}, MACREL AMP {df.macrel_amp.mean():.3f}")
    P("- Natural AMPs score 0.654 and random peptides 0.164 on the Table 2 scale "
      "(% called AMP, not mean probability) -- not directly comparable to these means.")

    txt = "\n".join(out)
    (d / "ABLATION_RESULTS.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
