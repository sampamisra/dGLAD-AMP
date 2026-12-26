# pretrain_amp_classifier.py
# Same architecture and training logic as the existing NoConvAmpClassifier
# Data: data/AMP_train.csv  /  data/AMP_test.csv

import os
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn import metrics

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# Config / seeds
# =========================
def set_seed(seed=36):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(36)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# File paths
# =========================
TRAIN_CSV = "data/AMP_train.csv"
TEST_CSV  = "data/AMP_test.csv"

# =========================
# Vocab
# =========================
VOCAB    = list("ACDEFGHIKLMNPQRSTVWY")
PAD_IDX  = 0
AA2IDX   = {aa: i + 1 for i, aa in enumerate(VOCAB)}   # 1..20, 0=PAD
MAX_LENGTH  = 25
VOCAB_SIZE  = 21

# =========================
# Hyperparams
# =========================
EMBED_DIM    = 128
LSTM1_HIDDEN = 64
LSTM2_HIDDEN = 100
POOL_KERNEL  = 5
LSTM_DROPOUT = 0.1

EPOCHS_CV    = 100
EPOCHS_FINAL = 42
BATCH_SIZE   = 128
LR           = 1e-3
PATIENCE     = 30          # manuscript: early stopping after 30 epochs without val-F1 improvement
N_SPLITS     = 10

SAVE_DIR_FOLDS  = "model_B_fixed_same_eval"
os.makedirs(SAVE_DIR_FOLDS, exist_ok=True)
FINAL_MODEL_PATH = os.path.join(SAVE_DIR_FOLDS, "amp_classifier_modelB_final.pt")

# =========================
# Utils
# =========================
def clean_sequence(seq):
    seq = str(seq).upper().strip()
    return "".join(aa for aa in seq if aa in AA2IDX)

def to_indices(seqs):
    return [[AA2IDX[aa] for aa in s] for s in seqs]

def pad_to_length(idxs, max_len=MAX_LENGTH):
    arr = np.zeros((len(idxs), max_len), dtype=np.int64)
    for i, seq in enumerate(idxs):
        L = min(len(seq), max_len)
        if L > 0:
            arr[i, :L] = np.array(seq[:L], dtype=np.int64)
    return arr

# =========================
# Dataset
# =========================
class AmpDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.int64)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])

# =========================
# Model
# =========================
class NoConvAmpClassifier(nn.Module):
    """Embedding -> LSTM(64) -> MaxPool1d(5) -> LSTM(100) -> Dense(sigmoid)"""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM, padding_idx=PAD_IDX)
        self.lstm1 = nn.LSTM(EMBED_DIM, LSTM1_HIDDEN, batch_first=True, dropout=LSTM_DROPOUT)
        self.pool  = nn.MaxPool1d(POOL_KERNEL)
        self.lstm2 = nn.LSTM(LSTM1_HIDDEN, LSTM2_HIDDEN, batch_first=True, dropout=LSTM_DROPOUT)
        self.fc    = nn.Linear(LSTM2_HIDDEN, 1)
        self.dense_emb = nn.Linear(21, EMBED_DIM, bias=False)

    def forward_indices(self, x_idx):
        x = self.embedding(x_idx)
        x1, _ = self.lstm1(x)
        x1 = self.pool(x1.permute(0, 2, 1)).permute(0, 2, 1)
        _, (h, _) = self.lstm2(x1)
        return torch.sigmoid(self.fc(h[-1]))

    def forward_dense(self, x_dense):
        x = self.dense_emb(x_dense)
        x1, _ = self.lstm1(x)
        x1 = self.pool(x1.permute(0, 2, 1)).permute(0, 2, 1)
        _, (h, _) = self.lstm2(x1)
        return torch.sigmoid(self.fc(h[-1]))

    def forward(self, x):
        if x.dtype in (torch.long, torch.int64):
            return self.forward_indices(x)
        if x.dim() == 3 and x.size(-1) == 21:
            return self.forward_dense(x)
        raise ValueError("Input must be Long indices (B,L) or Float one-hot (B,L,21).")

# =========================
# Training
# =========================
def train_one_fold(model, train_loader, val_loader, split_index):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()
    best_f1, no_improve = -1.0, 0
    best_state = None
    save_path  = os.path.join(SAVE_DIR_FOLDS, f"{split_index}.pt")

    for ep in range(1, EPOCHS_CV + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds.extend(model(xb.to(DEVICE)).cpu().numpy().ravel())
                labels.extend(yb.numpy().ravel())

        preds  = np.array(preds)
        labels = np.array(labels)
        f1  = metrics.f1_score(labels, (preds > 0.5).astype(int))
        auc = metrics.roc_auc_score(labels, preds)

        print(f"Epoch {ep}/{EPOCHS_CV} - loss: {np.mean(losses):.4f}  val_F1: {f1:.4f}  val_AUC: {auc:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, save_path)
            print(f"  -> best saved (F1={f1:.4f})")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# =========================
# Main
# =========================
def main():
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"Train file not found: {TRAIN_CSV}")
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"Test file not found: {TEST_CSV}")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    for df, name in [(train_df, TRAIN_CSV), (test_df, TEST_CSV)]:
        if "Sequence" not in df.columns or "Label" not in df.columns:
            raise ValueError(f"{name} must contain columns: Sequence, Label")

    train_df["Sequence"] = train_df["Sequence"].apply(clean_sequence)
    test_df["Sequence"]  = test_df["Sequence"].apply(clean_sequence)
    train_df = train_df[train_df["Sequence"].str.len() > 0].reset_index(drop=True)
    test_df  = test_df[test_df["Sequence"].str.len() > 0].reset_index(drop=True)

    print(f"\nTrain: pos={int((train_df.Label==1).sum())}  neg={int((train_df.Label==0).sum())}  total={len(train_df)}")
    print(f"Test : pos={int((test_df.Label==1).sum())}  neg={int((test_df.Label==0).sum())}  total={len(test_df)}")

    x_train = pad_to_length(to_indices(train_df["Sequence"].tolist()))
    y_train = train_df["Label"].astype(np.int64).to_numpy()
    x_test  = pad_to_length(to_indices(test_df["Sequence"].tolist()))
    y_test  = test_df["Label"].astype(np.int64).to_numpy()

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=36)
    oof_preds  = np.zeros((len(x_train), 1), dtype=float)
    test_preds = []

    for split_index, (tr_idx, va_idx) in enumerate(cv.split(x_train, y_train)):
        print(f"\n{'='*60}\nFold {split_index}\n{'='*60}")

        tr_ds = AmpDataset(x_train[tr_idx], y_train[tr_idx])
        va_ds = AmpDataset(x_train[va_idx], y_train[va_idx])
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = NoConvAmpClassifier().to(DEVICE)
        model = train_one_fold(model, tr_loader, va_loader, split_index)

        model.eval()
        with torch.no_grad():
            fold_test = []
            for xb, _ in DataLoader(AmpDataset(x_test, y_test), batch_size=256, shuffle=False):
                fold_test.extend(model(xb.to(DEVICE)).cpu().numpy().ravel())
            test_preds.append(np.array(fold_test))

            fold_val = []
            for xb, _ in DataLoader(va_ds, batch_size=256, shuffle=False):
                fold_val.extend(model(xb.to(DEVICE)).cpu().numpy().ravel())
            oof_preds[va_idx, 0] = np.array(fold_val)

    test_avg      = np.mean(np.stack(test_preds), axis=0).flatten()
    test_avg_bin  = (test_avg > 0.5).astype(int)
    val_preds_bin = (oof_preds > 0.5).astype(int)

    print("\n" + "="*60)
    print("FINAL PERFORMANCE")
    print("="*60)
    print(f"\nValidation AUC : {metrics.roc_auc_score(y_train, oof_preds):.4f}")
    print(f"Test AUC       : {metrics.roc_auc_score(y_test, test_avg):.4f}")
    print(f"\nValidation F1  : {metrics.f1_score(y_train, val_preds_bin):.4f}")
    print(f"Test F1        : {metrics.f1_score(y_test, test_avg_bin):.4f}")
    print(f"\nValidation sensitivity : {metrics.recall_score(y_train, val_preds_bin):.4f}")
    print(f"Test sensitivity       : {metrics.recall_score(y_test, test_avg_bin):.4f}")

    tn, fp, fn, tp = metrics.confusion_matrix(y_train, val_preds_bin).ravel()
    print(f"\nValidation specificity : {tn/(tn+fp):.4f}")
    tn, fp, fn, tp = metrics.confusion_matrix(y_test, test_avg_bin).ravel()
    print(f"Test specificity       : {tn/(tn+fp):.4f}")

    print(f"\nValidation accuracy : {metrics.accuracy_score(y_train, val_preds_bin):.4f}")
    print(f"Test accuracy       : {metrics.accuracy_score(y_test, test_avg_bin):.4f}")
    print(f"\nValidation MCC : {metrics.matthews_corrcoef(y_train, val_preds_bin):.4f}")
    print(f"Test MCC       : {metrics.matthews_corrcoef(y_test, test_avg_bin):.4f}")
    print(f"\nValidation Confusion Matrix:\n{metrics.confusion_matrix(y_train, val_preds_bin)}")
    print(f"\nTest Confusion Matrix:\n{metrics.confusion_matrix(y_test, test_avg_bin)}")

    # --- Final fit on full training set ---
    final_model  = NoConvAmpClassifier().to(DEVICE)
    final_loader = DataLoader(AmpDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    opt  = torch.optim.Adam(final_model.parameters(), lr=LR)
    crit = nn.BCELoss()

    final_model.train()
    for ep in range(1, EPOCHS_FINAL + 1):
        losses = []
        for xb, yb in final_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE).unsqueeze(1)
            opt.zero_grad()
            loss = crit(final_model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"FinalFit Epoch {ep}/{EPOCHS_FINAL} - loss: {np.mean(losses):.4f}")

    torch.save(final_model.state_dict(), FINAL_MODEL_PATH)
    print(f"\nSaved final model to: {FINAL_MODEL_PATH}")

if __name__ == "__main__":
    main()
