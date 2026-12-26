# test_amp_classifier.py
# Held-out test-set evaluation of the AMP classifier.
#
# Reads the fold checkpoints written by train_amp_classifier.py and scores them
# on data/AMP_test.csv, which is never seen during training or cross-validation.
#
# The prediction rule is the one used during training: the test score of a
# sequence is the mean sigmoid output of the 10 cross-validation fold models,
# thresholded at 0.5. The single model refit on all of the training data is
# reported alongside it for reference.
#
# train_amp_classifier.py prints these numbers but does not persist them, so
# this script exists to write them out as tables and as a prediction file that
# the figure scripts can read.
#
# Confidence intervals are percentile bootstrap over the test sequences,
# 2,000 resamples, seed 0.
#
# Usage:
#   python -m amp_ldm.scripts.test_amp_classifier
#   python -m amp_ldm.scripts.test_amp_classifier --out results/amp_classifier

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[2]      # repository root

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ckpt-dir", default="model_B_fixed_same_eval",
                    help="directory holding the fold checkpoints 0.pt .. 9.pt "
                         "written by train_amp_classifier.py")
parser.add_argument("--test-csv", default="data/AMP_test.csv",
                    help="held-out test split")
parser.add_argument("--out", default=".",
                    help="directory for the tables and prediction files")
parser.add_argument("--n-boot", type=int, default=2000,
                    help="bootstrap resamples for the confidence intervals")
args = parser.parse_args()


def resolve(p):
    """Interpret a relative path against the repository root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


OUT = resolve(args.out)
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB = list("ACDEFGHIKLMNPQRSTVWY")
AA2IDX = {aa: i + 1 for i, aa in enumerate(VOCAB)}          # 1..20; 0 = PAD
MAX_LENGTH, VOCAB_SIZE, PAD_IDX = 25, 21, 0
EMBED_DIM, LSTM1_HIDDEN, LSTM2_HIDDEN, POOL_KERNEL, LSTM_DROPOUT = 128, 64, 100, 5, 0.1


class NoConvAmpClassifier(nn.Module):
    """Same architecture as train_amp_classifier.py."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM, padding_idx=PAD_IDX)
        self.lstm1 = nn.LSTM(EMBED_DIM, LSTM1_HIDDEN, batch_first=True, dropout=LSTM_DROPOUT)
        self.pool = nn.MaxPool1d(POOL_KERNEL)
        self.lstm2 = nn.LSTM(LSTM1_HIDDEN, LSTM2_HIDDEN, batch_first=True, dropout=LSTM_DROPOUT)
        self.fc = nn.Linear(LSTM2_HIDDEN, 1)
        self.dense_emb = nn.Linear(21, EMBED_DIM, bias=False)

    def forward(self, x_idx):
        x = self.embedding(x_idx)
        x1, _ = self.lstm1(x)
        x1 = self.pool(x1.permute(0, 2, 1)).permute(0, 2, 1)
        _, (h, _) = self.lstm2(x1)
        return torch.sigmoid(self.fc(h[-1]))


def clean(seq):
    return "".join(a for a in str(seq).upper().strip() if a in AA2IDX)


def encode(seqs):
    arr = np.zeros((len(seqs), MAX_LENGTH), dtype=np.int64)
    for i, s in enumerate(seqs):
        idx = [AA2IDX[a] for a in s][:MAX_LENGTH]
        arr[i, :len(idx)] = idx
    return arr


def predict(ckpt, X):
    m = NoConvAmpClassifier().to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.tensor(X[i:i + 256], dtype=torch.long, device=DEVICE)
            out.extend(m(xb).cpu().numpy().ravel())
    return np.array(out)


def score(y, p, thr=0.5):
    b = (p > thr).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, b).ravel()
    return {
        "accuracy": metrics.accuracy_score(y, b),
        "sensitivity": metrics.recall_score(y, b),
        "specificity": tn / (tn + fp),
        "precision": metrics.precision_score(y, b),
        "f1": metrics.f1_score(y, b),
        "mcc": metrics.matthews_corrcoef(y, b),
        "auroc": metrics.roc_auc_score(y, p),
        "auprc": metrics.average_precision_score(y, p),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ----- data ------------------------------------------------------------------
df = pd.read_csv(resolve(args.test_csv), encoding="utf-8-sig")
df["Sequence"] = df["Sequence"].apply(clean)
df = df[df["Sequence"].str.len() > 0].reset_index(drop=True)
X, y = encode(df["Sequence"].tolist()), df["Label"].astype(int).to_numpy()
print(f"test set: {len(y)} sequences  "
      f"({int(y.sum())} positive / {int((1 - y).sum())} negative)")

# ----- predictions -----------------------------------------------------------
FOLD_DIR = resolve(args.ckpt_dir)
fold_ckpts = sorted(FOLD_DIR.glob("[0-9].pt"), key=lambda p: int(p.stem))
if not fold_ckpts:
    sys.exit(f"no fold checkpoints found in {FOLD_DIR}; "
             "run train_amp_classifier.py first")
fold_preds = np.stack([predict(c, X) for c in fold_ckpts])
p_ens = fold_preds.mean(axis=0)
print(f"ensemble of {len(fold_ckpts)} folds")

final_ckpt = FOLD_DIR / "amp_classifier_modelB_final.pt"
p_final = predict(final_ckpt, X) if final_ckpt.exists() else None

# ----- bootstrap confidence intervals on the ensemble ------------------------
rng = np.random.default_rng(0)
boot = []
for _ in range(args.n_boot):
    idx = rng.integers(0, len(y), len(y))
    if len(np.unique(y[idx])) < 2:
        continue
    boot.append(score(y[idx], p_ens[idx]))
bdf = pd.DataFrame(boot)

# ----- tables ----------------------------------------------------------------
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "mcc",
           "auroc", "auprc"]
LABEL = {"accuracy": "Accuracy", "sensitivity": "Sensitivity (recall)",
         "specificity": "Specificity", "precision": "Precision",
         "f1": "F1", "mcc": "MCC", "auroc": "AUROC", "auprc": "AUPRC"}

ens = score(y, p_ens)
fin = score(y, p_final) if p_final is not None else None
rows = []
for m in METRICS:
    lo, hi = np.percentile(bdf[m], [2.5, 97.5])
    rows.append({
        "metric": LABEL[m],
        "ensemble_10_fold": round(ens[m], 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "final_single_model": round(fin[m], 4) if fin else "",
    })
tab = pd.DataFrame(rows)

per_fold = pd.DataFrame([
    {"fold": int(c.stem), **{k: round(v, 4) for k, v in score(y, fold_preds[i]).items()}}
    for i, c in enumerate(fold_ckpts)
])

np.savez(OUT / "amp_classifier_test_preds.npz", y=y, ens=p_ens, folds=fold_preds,
         final=(p_final if p_final is not None else np.array([])))
tab.to_csv(OUT / "table_amp_classifier_test.csv", index=False)
per_fold.to_csv(OUT / "table_amp_classifier_per_fold.csv", index=False)
pd.DataFrame({"sequence": df["Sequence"], "label": y,
              "pred_ensemble": np.round(p_ens, 6)}).to_csv(
    OUT / "amp_classifier_test_predictions.csv", index=False)

with open(OUT / "table_amp_classifier_test.md", "w", encoding="utf-8") as fh:
    fh.write("# AMP classifier, held-out test set\n\n")
    fh.write(f"{len(y)} sequences ({int(y.sum())} positive / {int((1 - y).sum())} "
             "negative), never seen during training.\n")
    fh.write("Score = mean of the 10 cross-validation fold models, threshold 0.5. "
             f"95% CI: percentile bootstrap, {args.n_boot:,} resamples.\n\n")
    fh.write("| Metric | Ensemble (10 folds) | 95% CI | Final single model |\n")
    fh.write("|---|---|---|---|\n")
    for r in rows:
        fh.write(f"| {r['metric']} | {r['ensemble_10_fold']:.4f} | "
                 f"{r['ci95_low']:.4f}-{r['ci95_high']:.4f} | "
                 f"{r['final_single_model']} |\n")
    fh.write(f"\nConfusion matrix (ensemble): TP {ens['tp']}, TN {ens['tn']}, "
             f"FP {ens['fp']}, FN {ens['fn']}\n")

print("\n" + tab.to_string(index=False))
print(f"\nconfusion matrix: TP {ens['tp']}  TN {ens['tn']}  "
      f"FP {ens['fp']}  FN {ens['fn']}")
print(f"\nwrote {OUT / 'table_amp_classifier_test.csv'}")
