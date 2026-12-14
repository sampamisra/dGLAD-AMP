"""
amp_ldm/data/classifier_dataset.py
====================================
Dataset classes for pre-training the standalone AMP classifier
and MIC regressor.

Labeling rules (from paper):
───────────────────────────────────────────────────────────────────────────
MIC Threshold : MIC ≤ 10^1.5 ≈ 32 μg/mL  → active  / positive  (label=1)
                MIC >  10^1.5 ≈ 32 μg/mL  → inactive / negative (label=0)

Paper reports (after length filtering):
    Total  : 3,444  peptides
    Active : 2,126  (MIC ≤ 32 μg/mL)
    Inactive: 1,315 (MIC >  32 μg/mL)

AMP Classifier training sources:
    Positive (label=1):
        • unlabelled_positive.csv  (DRAMP confirmed AMPs)   ~20,313
        • mic_data.csv  where MIC ≤ 10^1.5                  ~2,126
    Negative (label=0):
        • unlabelled_negative.csv  (SwissProt non-AMPs)     ~25,762
        • mic_data.csv  where MIC >  10^1.5                 ~1,315

MIC Regressor training sources:
    • mic_data.csv only (regression on continuous log10 MIC value)
    • Stratified 90/10 train/val split preserving active/inactive ratio
───────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

log = logging.getLogger(__name__)

# ── Global constants ─────────────────────────────────────────────────────────
MIC_THRESHOLD_LOG10 = 1.5              # log10(31.6) ≈ log10(32 μg/mL)
MIC_THRESHOLD_UGML  = 10 ** MIC_THRESHOLD_LOG10   # 31.62 μg/mL
MIC_MIN             = -2.0             # normalisation lower bound (log10)
MIC_MAX             =  4.0             # normalisation upper bound (log10)

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")


# ── Helpers ──────────────────────────────────────────────────────────────────

def clean_seq(seq: str, min_len: int = 4, max_len: int = 25) -> Optional[str]:
    """Strip non-canonical AAs; return None if shorter than min_len or longer than max_len."""
    seq = "".join(c for c in seq.upper().strip() if c in AA_SET)
    if len(seq) < min_len or len(seq) > max_len:
        return None
    return seq


def mic_to_activity(value_log10: float) -> float:
    """Binary activity label from log10 MIC value."""
    return 1.0 if value_log10 <= MIC_THRESHOLD_LOG10 else 0.0


def normalise_mic(value_log10: float) -> float:
    """Normalise log10 MIC to [0, 1]."""
    return float(np.clip(
        (value_log10 - MIC_MIN) / (MIC_MAX - MIC_MIN), 0.0, 1.0
    ))


# ─────────────────────────────────────────────────────────────────────────────
# AMP Pre-train Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AMPPretrainDataset(Dataset):
    """
    Binary AMP classification dataset combining all labelled sources.

    Source composition:
    ┌──────────────────────────────────────────────────┬───────┐
    │ Source                                           │ Label │
    ├──────────────────────────────────────────────────┼───────┤
    │ unlabelled_positive.csv  (DRAMP AMPs)            │   1   │
    │ mic_data.csv  [MIC ≤ 10^1.5 ≈ 32 μg/mL] active  │   1   │
    │ unlabelled_negative.csv  (SwissProt non-AMPs)    │   0   │
    │ mic_data.csv  [MIC >  10^1.5 ≈ 32 μg/mL] inactive│  0   │
    └──────────────────────────────────────────────────┴───────┘
    """

    def __init__(
        self,
        pos_csv: str,
        neg_csv: str,
        max_len: int = 25,
        balance: bool = True,
        seed: int = 42,
    ):
        self.max_len = max_len
        pos_records: List[Dict] = []
        neg_records: List[Dict] = []

        # ── DRAMP / AMP-database positives ───────────────────────────────
        df = pd.read_csv(pos_csv)
        col = "Sequence" if "Sequence" in df.columns else "sequence"
        for _, row in df.iterrows():
            s = clean_seq(str(row[col]), max_len=max_len)
            if s:
                pos_records.append({"sequence": s, "source": "dramp"})

        # ── SwissProt negatives ───────────────────────────────────────────
        # Paper: "negative sequences are randomly cropped to match the
        # positive data set length distribution in order to avoid length bias"
        # SwissProt entries are full proteins (100s of AA), so we:
        #   1. Strip non-canonical AAs (no length filter yet)
        #   2. Crop to a length sampled from the positive length distribution
        #   3. Keep only if result is 4 ≤ len ≤ max_len
        pos_lengths = np.array([len(r["sequence"]) for r in pos_records], dtype=np.int64)
        rng_crop    = np.random.default_rng(seed)
        df = pd.read_csv(neg_csv)
        col = "Sequence" if "Sequence" in df.columns else "sequence"
        for _, row in df.iterrows():
            raw = "".join(c for c in str(row[col]).upper().strip() if c in AA_SET)
            if len(raw) < 4:
                continue
            # Sample a target length from the positive length distribution
            target_len = int(rng_crop.choice(pos_lengths))
            if len(raw) > target_len:
                start = int(rng_crop.integers(0, len(raw) - target_len + 1))
                raw = raw[start : start + target_len]
            # After cropping, validate 4 ≤ len ≤ max_len
            if 1 <= len(raw) <= max_len:
                neg_records.append({"sequence": raw, "source": "swissprot"})

        # ── Length distribution report ────────────────────────────────────
        pos_lens = np.array([len(r["sequence"]) for r in pos_records], dtype=np.int64)
        neg_lens = np.array([len(r["sequence"]) for r in neg_records], dtype=np.int64)
        def _len_stats(lens: np.ndarray) -> str:
            counts = np.bincount(lens.astype(np.int64), minlength=max_len + 1)
            hist   = "  ".join(
                f"{l}aa:{counts[l]}" for l in range(4, max_len + 1) if counts[l] > 0
            )
            return (
                f"n={len(lens):,}  min={lens.min()}  max={lens.max()}  "
                f"mean={lens.mean():.1f}  all≤{max_len}={bool((lens <= max_len).all())}\n"
                f"    distribution: {hist}"
            )

        log.info(
            f"[AMPPretrainDataset]  "
            f"POSITIVE: {len(pos_records):,} (AMP databases)  |  "
            f"NEGATIVE: {len(neg_records):,} (SwissProt, length-matched)\n"
            f"  Positive lengths — {_len_stats(pos_lens)}\n"
            f"  Negative lengths — {_len_stats(neg_lens)}"
        )

        # ── Optional balancing ────────────────────────────────────────────
        if balance:
            rng   = np.random.default_rng(seed)
            min_n = min(len(pos_records), len(neg_records))
            pos_records = list(rng.choice(pos_records, min_n, replace=False))   # type: ignore
            neg_records = list(rng.choice(neg_records, min_n, replace=False))   # type: ignore
            log.info(
                f"[AMPPretrainDataset]  Balanced to "
                f"{min_n} pos + {min_n} neg = {2*min_n} total"
            )

        # Attach labels and shuffle
        self.records = (
            [dict(r, label=1.0) for r in pos_records]
            + [dict(r, label=0.0) for r in neg_records]
        )
        np.random.default_rng(seed + 1).shuffle(self.records)   # type: ignore

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        return {
            "sequence": r["sequence"],
            "label":    torch.tensor(r["label"], dtype=torch.float32),
            "source":   r["source"],
        }

    def split(
        self, val_frac: float = 0.1, seed: int = 42
    ) -> Tuple["_SubsetAMP", "_SubsetAMP"]:
        rng   = np.random.default_rng(seed)
        idx   = rng.permutation(len(self.records)).tolist()
        n_val = max(1, int(len(idx) * val_frac))
        val_i = set(idx[:n_val])
        return (
            _SubsetAMP([self.records[i] for i in range(len(self)) if i not in val_i]),
            _SubsetAMP([self.records[i] for i in val_i]),
        )


class _SubsetAMP(Dataset):
    def __init__(self, records: List[Dict]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        return {
            "sequence": r["sequence"],
            "label":    torch.tensor(r["label"], dtype=torch.float32),
            "source":   r["source"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# MIC Pre-train Dataset
# ─────────────────────────────────────────────────────────────────────────────

class MICPretrainDataset(Dataset):
    """
    Regression dataset from mic_data.csv (GRAMPA).

    Per sample:
        sequence  : str
        mic_norm  : float32  normalised log10 MIC in [0,1]
        mic_raw   : float32  original log10 MIC value
        activity  : float32  1.0 if MIC ≤ 10^1.5 else 0.0
    """

    def __init__(
        self,
        csv_path: str,
        max_len: int = 25,
        mic_min: float = MIC_MIN,
        mic_max: float = MIC_MAX,
    ):
        self.mic_min = mic_min
        self.mic_max = mic_max
        self.max_len = max_len
        self.records: List[Dict] = []

        df = pd.read_csv(csv_path)
        n_active = 0
        for _, row in df.iterrows():
            s = clean_seq(str(row["sequence"]), max_len=max_len)
            if s is None:
                continue
            raw      = float(row["value"])
            norm     = normalise_mic(raw)
            activity = mic_to_activity(raw)
            self.records.append(
                dict(sequence=s, mic_norm=norm, mic_raw=raw, activity=activity)
            )
            if activity == 1.0:
                n_active += 1

        n_inactive = len(self.records) - n_active
        log.info(
            f"[MICPretrainDataset]  {len(self.records)} sequences  |  "
            f"active (MIC ≤ {MIC_THRESHOLD_UGML:.0f} μg/mL): {n_active}  |  "
            f"inactive: {n_inactive}  |  "
            f"threshold: log10={MIC_THRESHOLD_LOG10}"
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        return {
            "sequence": r["sequence"],
            "mic_norm": torch.tensor(r["mic_norm"], dtype=torch.float32),
            "mic_raw":  torch.tensor(r["mic_raw"],  dtype=torch.float32),
            "activity": torch.tensor(r["activity"], dtype=torch.float32),
        }

    def split(
        self, val_frac: float = 0.1, seed: int = 42
    ) -> Tuple["_SubsetMIC", "_SubsetMIC"]:
        """Stratified split — preserves active/inactive ratio."""
        rng        = np.random.default_rng(seed)
        active_i   = [i for i, r in enumerate(self.records) if r["activity"] == 1.0]
        inactive_i = [i for i, r in enumerate(self.records) if r["activity"] == 0.0]
        rng.shuffle(active_i)    # type: ignore
        rng.shuffle(inactive_i)  # type: ignore

        n_val_a = max(1, int(len(active_i)   * val_frac))
        n_val_i = max(1, int(len(inactive_i) * val_frac))
        val_i   = set(active_i[:n_val_a] + inactive_i[:n_val_i])

        train_r = [self.records[i] for i in range(len(self)) if i not in val_i]
        val_r   = [self.records[i] for i in val_i]

        log.info(
            f"[MICPretrainDataset]  Split → "
            f"train={len(train_r)}, val={len(val_r)}"
        )
        return (
            _SubsetMIC(train_r, self.mic_min, self.mic_max),
            _SubsetMIC(val_r,   self.mic_min, self.mic_max),
        )


class _SubsetMIC(Dataset):
    def __init__(self, records, mic_min, mic_max):
        self.records = records
        self.mic_min = mic_min
        self.mic_max = mic_max

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        return {
            "sequence": r["sequence"],
            "mic_norm": torch.tensor(r["mic_norm"], dtype=torch.float32),
            "mic_raw":  torch.tensor(r["mic_raw"],  dtype=torch.float32),
            "activity": torch.tensor(r["activity"], dtype=torch.float32),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate functions
# ─────────────────────────────────────────────────────────────────────────────

def amp_collate(batch: List[Dict]) -> Dict:
    return {
        "sequence": [b["sequence"] for b in batch],
        "label":    torch.stack([b["label"]  for b in batch]),
        "source":   [b["source"]  for b in batch],
    }


def mic_collate(batch: List[Dict]) -> Dict:
    return {
        "sequence": [b["sequence"] for b in batch],
        "mic_norm": torch.stack([b["mic_norm"] for b in batch]),
        "mic_raw":  torch.stack([b["mic_raw"]  for b in batch]),
        "activity": torch.stack([b["activity"] for b in batch]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factories
# ─────────────────────────────────────────────────────────────────────────────

def build_amp_dataloaders(
    pos_csv: str,
    neg_csv: str,
    batch_size: int = 64,
    val_frac: float = 0.1,
    num_workers: int = 4,
    max_len: int = 25,
) -> Tuple[DataLoader, DataLoader]:
    full = AMPPretrainDataset(
        pos_csv=pos_csv, neg_csv=neg_csv,
        max_len=max_len, balance=True,
    )
    train_ds, val_ds = full.split(val_frac)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True,
                   drop_last=True, collate_fn=amp_collate),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True,
                   collate_fn=amp_collate),
    )


def build_mic_dataloaders(
    mic_csv: str,
    batch_size: int = 32,
    val_frac: float = 0.1,
    num_workers: int = 4,
    max_len: int = 25,
    mic_min: float = MIC_MIN,
    mic_max: float = MIC_MAX,
) -> Tuple[DataLoader, DataLoader]:
    full = MICPretrainDataset(
        mic_csv, max_len=max_len, mic_min=mic_min, mic_max=mic_max
    )
    train_ds, val_ds = full.split(val_frac)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True,
                   drop_last=True, collate_fn=mic_collate),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True,
                   collate_fn=mic_collate),
    )
