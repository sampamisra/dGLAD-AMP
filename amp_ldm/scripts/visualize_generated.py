"""
amp_ldm/scripts/visualize_generated.py
=======================================
Figure 2-style physicochemical comparison across 4 groups:
  Positive (AMP) | Negative (non-AMP) | Generated Analog | Generated De-novo

Usage
-----
python -m amp_ldm.scripts.visualize_generated \
    --amptest  data/AMP_test.csv \
    --analog   results/analogs.csv \
    --denovo   results/generated.csv \
    --out      results/figure2.png
"""

import argparse
import math
import os
import random
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Physicochemical constants
# ---------------------------------------------------------------------------

EISENBERG = {
    "A":  0.25, "R": -1.76, "N": -0.64, "D": -0.72, "C":  0.04,
    "Q": -0.69, "E": -0.62, "G":  0.16, "H": -0.40, "I":  0.73,
    "L":  0.53, "K": -1.10, "M":  0.26, "F":  0.61, "P": -0.07,
    "S": -0.26, "T": -0.18, "W":  0.37, "Y":  0.02, "V":  0.54,
}

PKA_NTERM = 8.0
PKA_CTERM = 3.1
PKA_SIDE  = {"D": 3.9, "E": 4.1, "H": 6.0, "C": 8.3,
             "Y": 10.1, "K": 10.5, "R": 12.5}

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

# ---------------------------------------------------------------------------
# Property calculators
# ---------------------------------------------------------------------------

def net_charge(seq: str, ph: float = 7.0) -> float:
    charge  =  1 / (1 + 10 ** (ph - PKA_NTERM))
    charge -= 1 / (1 + 10 ** (PKA_CTERM - ph))
    for aa in seq.upper():
        if aa in ("K", "R", "H"):
            charge += 1 / (1 + 10 ** (ph - PKA_SIDE[aa]))
        elif aa in ("D", "E", "C", "Y"):
            charge -= 1 / (1 + 10 ** (PKA_SIDE[aa] - ph))
    return charge


def isoelectric_point(seq: str) -> float:
    lo, hi = 0.0, 14.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def hydrophobicity(seq: str) -> float:
    vals = [EISENBERG.get(aa, 0.0) for aa in seq.upper()]
    return sum(vals) / len(vals) if vals else 0.0


def hydrophobic_moment(seq: str, angle: float = 100.0) -> float:
    delta = math.radians(angle)
    h = [EISENBERG.get(aa, 0.0) for aa in seq.upper()]
    n = len(h)
    if n == 0:
        return 0.0
    sin_sum = sum(h[i] * math.sin((i + 1) * delta) for i in range(n))
    cos_sum = sum(h[i] * math.cos((i + 1) * delta) for i in range(n))
    return math.sqrt(sin_sum ** 2 + cos_sum ** 2) / n


def aa_composition(seq: str) -> dict:
    n = max(len(seq), 1)
    return {aa: seq.upper().count(aa) / n for aa in AA_ORDER}


def feature_vector(seq: str) -> np.ndarray:
    comp = [aa_composition(seq)[aa] for aa in AA_ORDER]
    return np.array([
        len(seq), net_charge(seq), isoelectric_point(seq),
        hydrophobicity(seq), hydrophobic_moment(seq),
    ] + comp, dtype=np.float32)


# ---------------------------------------------------------------------------
# Per-identity
# ---------------------------------------------------------------------------

def per_identity_to_set(query_seqs, ref_seqs, n_sample=500, seed=42):
    rng = random.Random(seed)
    ref_sample = rng.sample(ref_seqs, min(n_sample, len(ref_seqs)))
    scores = []
    for q in query_seqs:
        best = 0.0
        for r in ref_sample:
            L = max(len(q), len(r))
            if L == 0:
                continue
            matches = sum(a == b for a, b in zip(q.ljust(L), r.ljust(L)))
            best = max(best, matches / L * 100)
        scores.append(best)
    return scores


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_sequences(path: str) -> list:
    df = pd.read_csv(path)
    for c in ["sequence", "Sequence", "seq"]:
        if c in df.columns:
            col = c
            break
    else:
        col = df.columns[0]
    seqs = df[col].dropna().astype(str).str.upper()
    return seqs[seqs.str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$")].tolist()


def load_amp_test(path: str):
    df = pd.read_csv(path)
    df["Sequence"] = df["Sequence"].astype(str).str.upper()
    df = df[df["Sequence"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$")]
    return (df[df["Label"] == 1]["Sequence"].tolist(),
            df[df["Label"] == 0]["Sequence"].tolist())


def compute_props(seqs: list, label: str, max_n: int = 3000) -> pd.DataFrame:
    if len(seqs) > max_n:
        seqs = random.sample(seqs, max_n)
    return pd.DataFrame([{
        "label":  label,
        "length": len(s),
        "charge": net_charge(s),
        "pi":     isoelectric_point(s),
        "hydro":  hydrophobicity(s),
        "hm":     hydrophobic_moment(s),
    } for s in seqs])


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

COLORS = {
    "Positive":          "#6baed6",   # blue
    "Negative":          "#fc8d59",   # salmon
    "Generated Analog":  "#41ab5d",   # green
    "Generated De-novo": "#9e5fb5",   # purple
}
ORDER = list(COLORS.keys())

COMBINED_COLORS = {
    "AMPs":      "#9fb6c9",
    "Non-AMPs":  "#f4ad97",
    "Generated": "#5da342",
}
COMBINED_ORDER = list(COMBINED_COLORS.keys())


def violin_panel(ax, data: pd.DataFrame, col: str, ylabel: str, order=None, colors=None):
    order = order or ORDER
    colors = colors or COLORS
    positions = list(range(1, len(order) + 1))
    parts = ax.violinplot(
        [data[data.label == g][col].values for g in order],
        positions=positions,
        showmedians=True,
        showextrema=True,
        widths=0.65,
    )
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor([colors[g] for g in order][i])
        body.set_alpha(0.75)
    for part in ("cmedians", "cmins", "cmaxes", "cbars"):
        if part in parts:
            parts[part].set_color("black")
            parts[part].set_linewidth(0.8)
    # Q1/Q3 dashed lines
    for i, g in enumerate(order):
        vals = data[data.label == g][col].dropna().values
        if len(vals) == 0:
            continue
        q1, q3 = np.percentile(vals, [25, 75])
        pos = i + 1
        ax.hlines([q1, q3], pos - 0.15, pos + 0.15,
                  colors="black", linewidths=0.8, linestyles="dashed")
    ax.set_xticks(positions)
    ax.set_xticklabels(order, fontsize=7, rotation=15, ha="right")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    sns.despine(ax=ax)


def make_all_text_bold(fig):
    """Apply bold styling to all visible text in a matplotlib figure."""
    for ax in fig.axes:
        ax.title.set_fontweight("bold")
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_fontweight("bold")
        for text in ax.get_xticklabels() + ax.get_yticklabels():
            text.set_fontweight("bold")
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontweight("bold")


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def plot_figure(pos_seqs, neg_seqs, analog_seqs, denovo_seqs, out_path: str):
    print("Computing properties ...")
    df = pd.concat([
        compute_props(pos_seqs,    "Positive"),
        compute_props(neg_seqs,    "Negative"),
        compute_props(analog_seqs, "Generated Analog"),
        compute_props(denovo_seqs, "Generated De-novo"),
    ], ignore_index=True)

    fig = plt.figure(figsize=(12, 9))
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.62, wspace=0.42)

    ax_A = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_C = fig.add_subplot(gs[0, 2])
    ax_D = fig.add_subplot(gs[1, 0])
    ax_E = fig.add_subplot(gs[1, 1])
    ax_F = fig.add_subplot(gs[1, 2])
    ax_G = fig.add_subplot(gs[2:, :2])
    ax_H = fig.add_subplot(gs[2, 2])
    ax_I = fig.add_subplot(gs[3, 2])

    # ── A–E: Violin plots ─────────────────────────────────────────────
    violin_panel(ax_A, df, "length", "Length")
    violin_panel(ax_B, df, "charge", "Charge")
    violin_panel(ax_C, df, "pi",     "Isoelectric point")
    violin_panel(ax_D, df, "hydro",  "Hydrophobicity")
    violin_panel(ax_E, df, "hm",     "Hydrophobic moment")

    for ax, letter in zip([ax_A, ax_B, ax_C, ax_D, ax_E], "ABCDE"):
        ax.set_title(letter, fontweight="bold", fontsize=10, loc="left")

    # ── F: Per-identity histograms (analog + de-novo vs Positive) ────
    print("Computing per-identity scores ...")
    pid_analog = per_identity_to_set(analog_seqs, pos_seqs)
    pid_denovo = per_identity_to_set(denovo_seqs, pos_seqs)
    bins = np.linspace(0, 100, 21)
    ax_F.hist(pid_analog, bins=bins, alpha=0.7,
              color=COLORS["Generated Analog"],  label="Analog",  edgecolor="white", linewidth=0.3)
    ax_F.hist(pid_denovo, bins=bins, alpha=0.7,
              color=COLORS["Generated De-novo"], label="De-novo", edgecolor="white", linewidth=0.3)
    ax_F.set_xlabel("Per-identity (%)", fontsize=9)
    ax_F.set_ylabel("Count", fontsize=9)
    ax_F.legend(fontsize=7, frameon=False)
    ax_F.tick_params(labelsize=8)
    ax_F.set_title("F", fontweight="bold", fontsize=10, loc="left")
    sns.despine(ax=ax_F)

    # ── G: AA composition ─────────────────────────────────────────────
    print("Computing AA composition ...")
    def mean_comp(seqs):
        comps = [aa_composition(s) for s in seqs]
        return {aa: np.mean([c[aa] for c in comps]) for aa in AA_ORDER}

    comps = {g: mean_comp(s) for g, s in zip(ORDER, [pos_seqs, neg_seqs, analog_seqs, denovo_seqs])}

    x     = np.arange(len(AA_ORDER))
    n_grp = len(ORDER)
    width = 0.8 / n_grp
    offsets = np.linspace(-(n_grp - 1) / 2, (n_grp - 1) / 2, n_grp) * width

    for g, off in zip(ORDER, offsets):
        ax_G.bar(x + off, [comps[g][aa] for aa in AA_ORDER],
                 width, color=COLORS[g], label=g)

    ax_G.set_xticks(x)
    ax_G.set_xticklabels(AA_ORDER, fontsize=8)
    ax_G.set_xlabel("Amino acid", fontsize=9)
    ax_G.set_ylabel("Composition", fontsize=9)
    ax_G.legend(fontsize=7, frameon=False, ncol=2)
    ax_G.tick_params(axis="y", labelsize=8)
    ax_G.set_title("G", fontweight="bold", fontsize=10, loc="left")
    sns.despine(ax=ax_G)

    # ── H: t-SNE ──────────────────────────────────────────────────────
    print("Computing t-SNE ...")
    n_tsne = 600
    rng    = np.random.default_rng(42)

    def sample_feats(seqs, n):
        idx = rng.choice(len(seqs), min(n, len(seqs)), replace=False)
        return np.array([feature_vector(seqs[i]) for i in idx])

    def tsne_panel(ax, generated_seqs, generated_label, panel_title):
        groups = ["Positive", "Negative", generated_label]
        groups_seqs = [pos_seqs, neg_seqs, generated_seqs]
        Xs = [sample_feats(s, n_tsne) for s in groups_seqs]
        ns = [len(x) for x in Xs]

        X_all = StandardScaler().fit_transform(np.vstack(Xs))
        X_2d  = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000).fit_transform(X_all)

        start = 0
        scatter_kw = [
            dict(s=4,  alpha=0.35, rasterized=True, zorder=1),
            dict(s=4,  alpha=0.35, rasterized=True, zorder=2),
            dict(s=10, alpha=0.8, rasterized=True, zorder=4),
        ]
        for g, n, kw in zip(groups, ns, scatter_kw):
            ax.scatter(X_2d[start:start + n, 0], X_2d[start:start + n, 1],
                       c=COLORS[g], label=g, **kw)
            start += n

        ax.set_title(panel_title, fontweight="bold", fontsize=10, loc="left")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False, loc="upper right")
        sns.despine(ax=ax)

    tsne_panel(ax_H, analog_seqs, "Generated Analog", "H")
    tsne_panel(ax_I, denovo_seqs, "Generated De-novo", "I")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    make_all_text_bold(fig)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved -> {out_path}")
    plt.close(fig)


def plot_combined_figure(pos_seqs, neg_seqs, generated_seqs, out_path: str):
    """Figure with one combined Generated group, matching the 3-group layout."""
    print("Computing properties ...")
    df = pd.concat([
        compute_props(pos_seqs, "AMPs"),
        compute_props(neg_seqs, "Non-AMPs"),
        compute_props(generated_seqs, "Generated"),
    ], ignore_index=True)

    fig = plt.figure(figsize=(12, 9))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.42)

    ax_A = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_C = fig.add_subplot(gs[0, 2])
    ax_D = fig.add_subplot(gs[1, 0])
    ax_E = fig.add_subplot(gs[1, 1])
    ax_F = fig.add_subplot(gs[1, 2])
    ax_G = fig.add_subplot(gs[2, :2])
    ax_H = fig.add_subplot(gs[2, 2])

    violin_panel(ax_A, df, "length", "Length", COMBINED_ORDER, COMBINED_COLORS)
    violin_panel(ax_B, df, "charge", "Charge", COMBINED_ORDER, COMBINED_COLORS)
    violin_panel(ax_C, df, "pi", "Isoelectric point", COMBINED_ORDER, COMBINED_COLORS)
    violin_panel(ax_D, df, "hydro", "Hydrophobicity", COMBINED_ORDER, COMBINED_COLORS)
    violin_panel(ax_E, df, "hm", "Hydrophobic moment", COMBINED_ORDER, COMBINED_COLORS)

    for ax, letter in zip([ax_A, ax_B, ax_C, ax_D, ax_E], "ABCDE"):
        ax.set_title(letter, fontweight="bold", fontsize=10, loc="left")

    print("Computing per-identity scores ...")
    pid_generated = per_identity_to_set(generated_seqs, pos_seqs)
    ax_F.hist(pid_generated, bins=np.linspace(0, 100, 31), alpha=0.9,
              color="#cfd4d4", edgecolor="white", linewidth=0.3)
    ax_F.set_xlabel("Per-identity (%)", fontsize=9)
    ax_F.set_ylabel("Count", fontsize=9)
    ax_F.tick_params(labelsize=8)
    ax_F.set_title("F", fontweight="bold", fontsize=10, loc="left")
    sns.despine(ax=ax_F)

    print("Computing AA composition ...")
    def mean_comp(seqs):
        comps = [aa_composition(s) for s in seqs]
        return {aa: np.mean([c[aa] for c in comps]) for aa in AA_ORDER}

    comps = {g: mean_comp(s) for g, s in zip(COMBINED_ORDER, [pos_seqs, neg_seqs, generated_seqs])}
    x = np.arange(len(AA_ORDER))
    n_grp = len(COMBINED_ORDER)
    width = 0.8 / n_grp
    offsets = np.linspace(-(n_grp - 1) / 2, (n_grp - 1) / 2, n_grp) * width
    for g, off in zip(COMBINED_ORDER, offsets):
        ax_G.bar(x + off, [comps[g][aa] for aa in AA_ORDER],
                 width, color=COMBINED_COLORS[g], label=g)
    ax_G.set_xticks(x)
    ax_G.set_xticklabels(AA_ORDER, fontsize=8)
    ax_G.set_xlabel("Amino acid", fontsize=9)
    ax_G.set_ylabel("Composition", fontsize=9)
    ax_G.legend(fontsize=7, frameon=False, ncol=3)
    ax_G.tick_params(axis="y", labelsize=8)
    ax_G.set_title("G", fontweight="bold", fontsize=10, loc="left")
    sns.despine(ax=ax_G)

    print("Computing t-SNE ...")
    rng = np.random.default_rng(42)

    def sample_feats(seqs, n):
        idx = rng.choice(len(seqs), min(n, len(seqs)), replace=False)
        return np.array([feature_vector(seqs[i]) for i in idx])

    Xs = [sample_feats(s, 600) for s in [pos_seqs, neg_seqs, generated_seqs]]
    ns = [len(x) for x in Xs]
    X_all = StandardScaler().fit_transform(np.vstack(Xs))
    X_2d = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000).fit_transform(X_all)

    start = 0
    scatter_kw = [
        dict(s=6, alpha=0.35, rasterized=True, zorder=1),
        dict(s=6, alpha=0.35, rasterized=True, zorder=2),
        dict(s=12, alpha=0.75, rasterized=True, zorder=4),
    ]
    for g, n, kw in zip(COMBINED_ORDER, ns, scatter_kw):
        ax_H.scatter(X_2d[start:start + n, 0], X_2d[start:start + n, 1],
                     c=COMBINED_COLORS[g], label=g, **kw)
        start += n
    ax_H.set_title("H", fontweight="bold", fontsize=10, loc="left")
    ax_H.tick_params(labelsize=8)
    ax_H.legend(fontsize=7, frameon=False, loc="upper right")
    sns.despine(ax=ax_H)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    make_all_text_bold(fig)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved -> {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--amptest", default="data/AMP_test.csv",
                   help="CSV with Sequence + Label (1=AMP, 0=non-AMP)")
    p.add_argument("--analog",  default="results/analogs_amp_like_strict.csv")
    p.add_argument("--denovo",  default="results/denovo_amp_like_strict.csv")
    p.add_argument("--out",     default="results/figure2_amp_like_strict.png")
    p.add_argument("--view", choices=["separate", "combined"], default="separate",
                   help="separate = Positive/Negative/Generated Analog/Generated De-novo; combined = AMPs/Non-AMPs/Generated")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    for label, path in [
        ("AMP test", args.amptest),
        ("filtered analog", args.analog),
        ("filtered de-novo", args.denovo),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{label} file not found: {path}. "
                "Run generate_filter_positive_like.py first to create the filtered CSVs."
            )

    print(f"Loading Positive/Negative from {args.amptest}")
    pos_seqs, neg_seqs = load_amp_test(args.amptest)
    print(f"  -> Positive: {len(pos_seqs)}  Negative: {len(neg_seqs)}")

    print(f"Loading Generated Analog  from {args.analog}")
    analog_seqs = load_sequences(args.analog)
    print(f"  -> {len(analog_seqs)} sequences")

    print(f"Loading Generated De-novo from {args.denovo}")
    denovo_seqs = load_sequences(args.denovo)
    print(f"  -> {len(denovo_seqs)} sequences")

    if args.view == "combined":
        generated_seqs = list(dict.fromkeys(analog_seqs + denovo_seqs))
        print(f"Combined Generated: {len(generated_seqs)} unique sequences")
        plot_combined_figure(pos_seqs, neg_seqs, generated_seqs, args.out)
    else:
        plot_figure(pos_seqs, neg_seqs, analog_seqs, denovo_seqs, args.out)
