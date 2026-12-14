"""
Sequence novelty: identity of each generated peptide to its closest training AMP.

Low identity to the training set is the standard novelty metric for peptide generators and
is the first row of KPPepGen's benchmark table (Wang et al., Adv Sci 2025, 12, e07457).

Exhaustive pairwise alignment is ~10 million comparisons, so a 3-mer Jaccard prefilter
selects the `--prefilter` most similar training sequences per query and only those are
aligned. Because identity and 3-mer overlap are strongly related, the prefilter rarely
discards the true nearest neighbour; `--prefilter 0` disables it for an exact (slow) run.

Alignment is global Needleman-Wunsch (Bio.Align.PairwiseAligner, BLOSUM62, gap -10/-0.5) and
identity is matches divided by the longer sequence, so a short peptide embedded in a longer
one does not score 100%.

Usage:
    python compute_novelty.py --out results/novelty.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
VOCAB = set("ACDEFGHIKLMNPQRSTVWY")


def clean(s):
    return "".join(c for c in str(s).upper() if c in VOCAB)


def kmers(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)} or {s}


def build_index(refs, k=3):
    idx = defaultdict(set)
    for i, r in enumerate(refs):
        for km in kmers(r, k):
            idx[km].add(i)
    return idx


def shortlist(q, idx, n, k=3):
    hits = defaultdict(int)
    for km in kmers(q, k):
        for i in idx.get(km, ()):
            hits[i] += 1
    return [i for i, _ in sorted(hits.items(), key=lambda t: -t[1])[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefilter", type=int, default=60,
                    help="candidates aligned per query; 0 = exhaustive")
    ap.add_argument("--n-known", type=int, default=1500,
                    help="training AMPs sampled for the leave-one-out reference")
    ap.add_argument("--out", default=str(RESULTS / "novelty.csv"))
    args = ap.parse_args()

    tr = pd.read_csv(REPO / "data" / "AMP_train.csv")
    refs = [clean(s) for s in tr[tr.Label == 1].Sequence]
    refs = [r for r in refs if len(r) >= 5]
    print(f"{len(refs)} training AMPs")

    # A leave-one-out sample of the training set itself gives the reference: how similar
    # are natural AMPs to each other? Without it the generated numbers have no scale.
    rng = np.random.default_rng(0)
    known = list(rng.choice(refs, min(args.n_known, len(refs)), replace=False))
    sets = {
        "known AMP": pd.Series(known),
        "analog": pd.read_csv(RESULTS / "analogs_amp_like_strict_pool.csv").sequence,
        "de novo": pd.read_csv(RESULTS / "denovo_amp_like_strict_pool.csv").sequence,
    }

    al = PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -10, -0.5

    idx = build_index(refs) if args.prefilter else None
    rows = []
    for name, seqs in sets.items():
        qs = [clean(s) for s in seqs]
        qs = [q for q in qs if q]
        for n, q in enumerate(qs):
            cand = shortlist(q, idx, args.prefilter) if idx else range(len(refs))
            best = 0.0
            for i in cand:
                r = refs[i]
                if name == "known AMP" and r == q:      # leave-one-out
                    continue
                aln = al.align(q, r)[0]
                a, b = aln[0], aln[1]
                m = sum(1 for x, y in zip(a, b) if x == y and x != "-")
                best = max(best, m / max(len(q), len(r)))
            rows.append({"source": name, "sequence": q, "length": len(q),
                         "max_identity": round(100 * best, 2)})
            if (n + 1) % 200 == 0:
                print(f"  {name}: {n + 1}/{len(qs)}", flush=True)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    print(out.groupby("source").max_identity
          .describe()[["mean", "50%", "min", "max"]].round(1).to_string())
    for s, g in out.groupby("source"):
        print(f"{s}: {(g.max_identity < 40).mean():.0%} below 40% identity")


if __name__ == "__main__":
    main()
