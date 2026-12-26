# pretrain_mic_regression.py
# MIC regressor using VeltriNet (Conv1d + LSTM)
# Train : data/MIC_train.csv
# Test  : data/MIC_test.csv
# 10-fold CV + final fit

import json
import os
import random
from typing import List

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= Config =========
SEED       = 36
MIN_LENGTH = 0
MAX_LENGTH = 25
BATCH_SIZE = 64
EPOCHS     = 100
PATIENCE   = 30
LR         = 1e-3

TARGET_COL = "log10_MIC"   # continuous log10(MIC/uM); NOT the binary "Label" column

DATA_TRAIN_PATH = "data/MIC_train.csv"
DATA_TEST_PATH  = "data/MIC_test.csv"

SAVE_DIR = "model_mic_regression"
os.makedirs(SAVE_DIR, exist_ok=True)

# ========= Reproducibility =========
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ========= Tokenisation =========
ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_ID = {aa: i for i, aa in enumerate(ALPHABET, start=1)}  # 1..20; 0=PAD

def encode_seq(s: str) -> List[int]:
    return [AA_TO_ID.get(ch, 0) for ch in str(s).strip().upper()]

def pad_sequences(idxs: List[List[int]], maxlen: int) -> np.ndarray:
    out = np.zeros((len(idxs), maxlen), dtype=np.int64)
    for i, arr in enumerate(idxs):
        arr = arr[:maxlen]
        out[i, :len(arr)] = arr
    return out

# ========= Data loading =========
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
    df["Sequence"] = df["Sequence"].str.replace(r"[^ACDEFGHIKLMNPQRSTVWY]", "", regex=True)
    df = df[df["Sequence"].str.len().between(MIN_LENGTH, MAX_LENGTH, inclusive="both")]
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(np.float32)
    return df.reset_index(drop=True)

for p in [DATA_TRAIN_PATH, DATA_TEST_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"CSV not found: {p}")

train_df = clean_df(pd.read_csv(DATA_TRAIN_PATH, encoding="utf-8-sig"))
test_df  = clean_df(pd.read_csv(DATA_TEST_PATH,  encoding="utf-8-sig"))

x_train = pad_sequences([encode_seq(s) for s in train_df["Sequence"]], MAX_LENGTH)
y_train = train_df[TARGET_COL].values.astype(np.float32)

x_test  = pad_sequences([encode_seq(s) for s in test_df["Sequence"]], MAX_LENGTH)
y_test  = test_df[TARGET_COL].values.astype(np.float32)

print(f"\nTrain : n={len(y_train)}  mean={y_train.mean():.3f}  std={y_train.std():.3f}")
print(f"Test  : n={len(y_test)}   mean={y_test.mean():.3f}  std={y_test.std():.3f}")

# ========= Dataset =========
class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.float32)
    def __len__(self):  return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.y[i]

# ========= Model (VeltriNet) =========
class VeltriNet(nn.Module):
    """Emb(21,128) -> Conv1d(64,k=16) -> MaxPool(5) -> LSTM(100) -> Dense(linear)"""
    def __init__(self):
        super().__init__()
        self.emb  = nn.Embedding(21, 128, padding_idx=0)
        self.conv = nn.Conv1d(128, 64, kernel_size=16, padding=16 // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(5)
        self.lstm = nn.LSTM(64, 100, batch_first=True, dropout=0.1)
        self.fc   = nn.Linear(100, 1)

    def forward(self, x):
        x = self.emb(x).transpose(1, 2)       # (N,128,L)
        x = self.pool(self.relu(self.conv(x))) # (N,64,L')
        x = x.transpose(1, 2)                 # (N,L',64)
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1]).squeeze(-1)     # raw linear output

# ========= Training =========
def train_with_logger(model, train_loader, val_loader, save_path):
    model = model.to(DEVICE)
    opt  = torch.optim.Adam(model.parameters(), lr=LR)
    mse  = nn.MSELoss()
    best_rmse, no_improve, best_state = float("inf"), 0, None

    for ep in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            mse(model(xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pv, tv = [], []
            for xb, yb in val_loader:
                pv.append(model(xb.to(DEVICE)).cpu().numpy())
                tv.append(yb.numpy())
            pv = np.concatenate(pv)
            tv = np.concatenate(tv)
            rmse = np.sqrt(mean_squared_error(tv, pv))
            mae  = mean_absolute_error(tv, pv)
            try:    r, _ = pearsonr(tv, pv)
            except: r    = float("nan")

        if rmse < best_rmse:
            best_rmse, no_improve = rmse, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, save_path)
            print(f"  Epoch {ep} -> best RMSE: {rmse:.4f}  MAE: {mae:.4f}  r: {r:.4f}  [saved]")
        else:
            no_improve += 1
            print(f"  Epoch {ep}    curr RMSE: {rmse:.4f}  MAE: {mae:.4f}  r: {r:.4f}")
            if no_improve >= PATIENCE:
                print("  Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in DataLoader(SeqDataset(X, np.zeros(len(X), dtype=np.float32)), batch_size=10000, shuffle=False):
            out.append(model(xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

def standardiser(y):
    """Mean/std of a fold's training targets (std guarded against zero)."""
    mu = float(np.mean(y))
    sd = float(np.std(y))
    return mu, (sd if sd > 1e-8 else 1.0)

# ========= 10-fold CV =========
cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
oof_preds       = np.zeros(len(x_train), dtype=np.float32)
test_preds_list = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(x_train), 1):
    print(f"\n{'='*50}\nFold {fold}\n{'='*50}")

    X_tr,  X_val = x_train[tr_idx], x_train[val_idx]
    y_tr,  y_val = y_train[tr_idx], y_train[val_idx]

    # Standardise targets with this fold's training mean/std; predictions are
    # converted back to the log10(MIC/uM) scale before they are averaged.
    mu_f, sd_f = standardiser(y_tr)
    y_tr_s, y_val_s = (y_tr - mu_f) / sd_f, (y_val - mu_f) / sd_f

    tr_loader  = DataLoader(SeqDataset(X_tr,  y_tr_s),  batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SeqDataset(X_val, y_val_s), batch_size=10000,      shuffle=False)

    model = VeltriNet()
    fold_save = os.path.join(SAVE_DIR, f"mic_regressor_fold{fold}_best.pt")
    model = train_with_logger(model, tr_loader, val_loader, fold_save)

    oof_preds[val_idx] = predict(model, X_val) * sd_f + mu_f
    test_preds_list.append(predict(model, x_test) * sd_f + mu_f)

# ========= Aggregate & evaluate =========
test_avg = np.mean(np.stack(test_preds_list), axis=0)

def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    r,  pval_r  = pearsonr(y_true, y_pred)
    rho, pval_s = spearmanr(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"  RMSE    : {rmse:.4f}")
    print(f"  MAE     : {mae:.4f}")
    print(f"  R²      : {r2:.4f}")
    print(f"  Pearson : {r:.4f}  (p={pval_r:.2e})")
    print(f"  Spearman: {rho:.4f}  (p={pval_s:.2e})")

report("Validation (OOF)", y_train, oof_preds)
report("Test",             y_test,  test_avg)

# ========= Final fit on full train, validate on test =========
print("\n\nFinal fit on full training set...")
mu_all, sd_all = standardiser(y_train)
final_tr_loader  = DataLoader(SeqDataset(x_train, (y_train - mu_all) / sd_all),
                              batch_size=BATCH_SIZE, shuffle=True)
final_val_loader = DataLoader(SeqDataset(x_test,  (y_test  - mu_all) / sd_all),
                              batch_size=10000,      shuffle=False)

model_final = VeltriNet()
final_save  = os.path.join(SAVE_DIR, "mic_regressor_best.pt")
model_final = train_with_logger(model_final, final_tr_loader, final_val_loader, final_save)

# The network predicts standardised targets; store the transform so callers can
# recover log10(MIC/uM) as  pred * sd + mu.
scale_path = os.path.join(SAVE_DIR, "mic_regressor_target_scale.json")
with open(scale_path, "w", encoding="utf-8") as fh:
    json.dump({"target_col": TARGET_COL, "mean": mu_all, "std": sd_all}, fh, indent=2)

print(f"\nSaved final model to: {final_save}")
print(f"Saved target transform to: {scale_path}  (mean={mu_all:.4f}, std={sd_all:.4f})")
