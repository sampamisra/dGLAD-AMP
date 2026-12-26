# test_mic_regressor.py
# Held-out test-set evaluation of the MIC regressor.
#
# Reads the fold checkpoints written by train_mic_regressor.py and scores them
# on data/MIC_test.csv, which is never seen during training or cross-validation.
# The target is the continuous log10(MIC/uM) column, not the binary Label.
#
# The prediction rule is the one used during training: each fold model is
# trained on targets standardised by that fold's own training mean and standard
# deviation, so its output is converted back to the log10(MIC/uM) scale before
# the folds are averaged. Those per-fold statistics are not stored in the
# checkpoints, so this script recovers them by replaying the same split
# (KFold, 10 splits, shuffle, random_state = SEED) over the same cleaned
# training set. The split is deterministic, so the values are exact.
#
# train_mic_regressor.py prints these numbers but does not persist them, so this
# script exists to write them out as tables and as a prediction file that the
# figure scripts can read.
#
# Usage:
#   python -m amp_ldm.scripts.test_mic_regressor
#   python -m amp_ldm.scripts.test_mic_regressor --out results/mic_regressor

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]      # repository root

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ckpt-dir", default="model_mic_regression",
                    help="directory holding mic_regressor_fold*_best.pt written "
                         "by train_mic_regressor.py")
parser.add_argument("--train-csv", default="data/MIC_train.csv",
                    help="training split, read only to replay the fold split "
                         "and recover each fold's target standardisation")
parser.add_argument("--test-csv", default="data/MIC_test.csv",
                    help="held-out test split")
parser.add_argument("--out", default=".",
                    help="directory for the tables and prediction files")
args = parser.parse_args()


def resolve(p):
    """Interpret a relative path against the repository root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


OUT = resolve(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# These must match train_mic_regressor.py exactly, or the replayed fold split
# will not line up with the checkpoints.
SEED = 36
MIN_LENGTH, MAX_LENGTH = 0, 25
N_SPLITS = 10
TARGET_COL = "log10_MIC"

ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_ID = {aa: i for i, aa in enumerate(ALPHABET, start=1)}     # 1..20; 0 = PAD


class VeltriNet(nn.Module):
    """Same architecture as train_mic_regressor.py.

    Emb(21,128) -> Conv1d(64, k=16) -> MaxPool(5) -> LSTM(100) -> Dense(linear)
    """

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(21, 128, padding_idx=0)
        self.conv = nn.Conv1d(128, 64, kernel_size=16, padding=16 // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(5)
        self.lstm = nn.LSTM(64, 100, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(100, 1)

    def forward(self, x):
        x = self.emb(x).transpose(1, 2)
        x = self.pool(self.relu(self.conv(x))).transpose(1, 2)
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1]).squeeze(-1)


def clean_df(df):
    """Identical to clean_df in train_mic_regressor.py."""
    df = df.copy()
    df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
    df["Sequence"] = df["Sequence"].str.replace(
        r"[^ACDEFGHIKLMNPQRSTVWY]", "", regex=True)
    df = df[df["Sequence"].str.len().between(MIN_LENGTH, MAX_LENGTH, inclusive="both")]
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(np.float32)
    return df.reset_index(drop=True)


def encode(seqs):
    arr = np.zeros((len(seqs), MAX_LENGTH), dtype=np.int64)
    for i, s in enumerate(seqs):
        idx = [AA_TO_ID.get(c, 0) for c in str(s).strip().upper()][:MAX_LENGTH]
        arr[i, :len(idx)] = idx
    return arr


def predict(ckpt, X):
    """Standardised-scale predictions from one fold checkpoint."""
    m = VeltriNet().to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.tensor(X[i:i + 4096], dtype=torch.long, device=DEVICE)
            out.append(m(xb).cpu().numpy())
    return np.concatenate(out)


def standardiser(y):
    """Identical to standardiser in train_mic_regressor.py."""
    mu = float(np.mean(y))
    sd = float(np.std(y))
    return mu, (sd if sd > 1e-8 else 1.0)


def report(y_true, y_pred):
    r, p_r = pearsonr(y_true, y_pred)
    rho, p_s = spearmanr(y_true, y_pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Pearson r": float(r),
        "Spearman rho": float(rho),
        "_p_pearson": float(p_r),
        "_p_spearman": float(p_s),
    }


# ----- data ------------------------------------------------------------------
train_df = clean_df(pd.read_csv(resolve(args.train_csv), encoding="utf-8-sig"))
test_df = clean_df(pd.read_csv(resolve(args.test_csv), encoding="utf-8-sig"))

x_train = encode(train_df["Sequence"])
y_train = train_df[TARGET_COL].to_numpy(dtype=np.float32)
x_test = encode(test_df["Sequence"])
y_test = test_df[TARGET_COL].to_numpy(dtype=np.float32)

print(f"train: {len(y_train)} sequences   "
      f"mean={y_train.mean():.3f}  std={y_train.std():.3f}")
print(f"test : {len(y_test)} sequences   "
      f"mean={y_test.mean():.3f}  std={y_test.std():.3f}")

# ----- fold checkpoints -------------------------------------------------------
CKPT_DIR = resolve(args.ckpt_dir)
fold_ckpts = sorted(CKPT_DIR.glob("mic_regressor_fold*_best.pt"),
                    key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
if not fold_ckpts:
    sys.exit(f"no fold checkpoints found in {CKPT_DIR}; "
             "run train_mic_regressor.py first")
if len(fold_ckpts) != N_SPLITS:
    sys.exit(f"found {len(fold_ckpts)} fold checkpoints in {CKPT_DIR}, "
             f"expected {N_SPLITS}")

# Replay the training split to recover each fold's target standardisation.
cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof = np.zeros(len(y_train), dtype=np.float32)
test_per_fold, scales = [], []

for ckpt, (tr_idx, val_idx) in zip(fold_ckpts, cv.split(x_train)):
    mu, sd = standardiser(y_train[tr_idx])
    scales.append({"fold": int("".join(c for c in ckpt.stem if c.isdigit())),
                   "mean": round(mu, 6), "std": round(sd, 6)})
    oof[val_idx] = predict(ckpt, x_train[val_idx]) * sd + mu
    test_per_fold.append(predict(ckpt, x_test) * sd + mu)

test_per_fold = np.stack(test_per_fold)
p_ens = test_per_fold.mean(axis=0)
print(f"ensemble of {len(fold_ckpts)} folds   "
      f"predicted log10(MIC/uM) range {p_ens.min():.3f} .. {p_ens.max():.3f}")

# ----- the single model refit on all of the training data ---------------------
p_final = None
final_ckpt = CKPT_DIR / "mic_regressor_best.pt"
scale_file = CKPT_DIR / "mic_regressor_target_scale.json"
if final_ckpt.exists():
    if scale_file.exists():
        sc = json.loads(scale_file.read_text(encoding="utf-8"))
        mu_all, sd_all = float(sc["mean"]), float(sc["std"])
    else:
        mu_all, sd_all = standardiser(y_train)
    p_final = predict(final_ckpt, x_test) * sd_all + mu_all

# ----- tables -----------------------------------------------------------------
oof_m = report(y_train, oof)
ens_m = report(y_test, p_ens)
fin_m = report(y_test, p_final) if p_final is not None else None
METRICS = ["RMSE", "MAE", "R2", "Pearson r", "Spearman rho"]

rows = [{"metric": m,
         "validation_oof": round(oof_m[m], 4),
         "test_ensemble_10_fold": round(ens_m[m], 4),
         "test_final_single_model": round(fin_m[m], 4) if fin_m else ""}
        for m in METRICS]
tab = pd.DataFrame(rows)

per_fold = pd.DataFrame([
    {"fold": scales[i]["fold"],
     **{k: round(v, 4) for k, v in report(y_test, test_per_fold[i]).items()
        if not k.startswith("_")}}
    for i in range(len(fold_ckpts))
])

np.savez(OUT / "mic_regression_preds.npz",
         y=y_test,
         **{"log10-MIC regressor (10-fold ensemble)": p_ens},
         ens=p_ens, folds=test_per_fold,
         final=(p_final if p_final is not None else np.array([])),
         oof=oof, y_train=y_train)
tab.to_csv(OUT / "table_mic_regressor_test.csv", index=False)
per_fold.to_csv(OUT / "table_mic_regressor_per_fold.csv", index=False)
pd.DataFrame(scales).to_csv(OUT / "table_mic_regressor_fold_target_scale.csv",
                            index=False)
pd.DataFrame({"sequence": test_df["Sequence"], "log10_MIC": y_test,
              "pred_ensemble": np.round(p_ens, 6)}).to_csv(
    OUT / "mic_regressor_test_predictions.csv", index=False)

with open(OUT / "table_mic_regressor_test.md", "w", encoding="utf-8") as fh:
    fh.write("# MIC regressor, held-out test set\n\n")
    fh.write(f"`{args.test_csv}`, {len(y_test)} sequences, never seen during "
             "training. Target: continuous log10(MIC/uM).\n")
    fh.write("Prediction = mean of the 10 cross-validation fold models, each "
             "converted back from its own standardised target scale.\n\n")
    fh.write("| Metric | Validation (out-of-fold) | Test (10-fold ensemble) | "
             "Test (final single model) |\n")
    fh.write("|---|---|---|---|\n")
    for r in rows:
        fh.write(f"| {r['metric']} | {r['validation_oof']:.4f} | "
                 f"{r['test_ensemble_10_fold']:.4f} | "
                 f"{r['test_final_single_model']} |\n")
    fh.write(f"\nTest set: Pearson p = {ens_m['_p_pearson']:.2e}, "
             f"Spearman p = {ens_m['_p_spearman']:.2e}.\n")

print("\n" + tab.to_string(index=False))
print(f"\nwrote {OUT / 'table_mic_regressor_test.csv'}")
