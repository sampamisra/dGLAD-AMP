"""
amp_ldm/data/dataset.py
=======================
Dataset classes for:
  1. MICDataset        – sequences with measured MIC values (GRAMPA)
  2. AMPDataset        – labelled AMP positive / negative sequences
  3. UniProtDataset    – unlabelled sequences for diversity
  4. CombinedDataset   – mix all sources for latent-AE pre-training
  5. DiffusionDataset  – pre-encoded latents + conditions for LDM training
"""

from __future__ import annotations
import os
import re
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from amp_ldm.config import (
    AMPLDMConfig, AA_TO_IDX, VOCAB_SIZE, PAD_IDX, MASK_IDX
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
AA_SET = set("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(seq: str, max_len: int = 25) -> Optional[str]:
    """Strip non-standard characters; truncate to max_len (paper: ≤25 AA); return None if too short."""
    seq = seq.upper().strip()
    seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq)
    if len(seq) < 4:
        return None
    return seq[:max_len]          # hard-truncate to max_len


def seq_to_tensor(seq: str, max_len: int = 25) -> torch.Tensor:
    """Encode AA sequence to integer tensor (padded)."""
    ids = [AA_TO_IDX.get(aa, AA_TO_IDX["<unk>"]) for aa in seq]
    # Pad
    ids += [PAD_IDX] * (max_len - len(ids))
    return torch.tensor(ids[:max_len], dtype=torch.long)


def attention_mask(seq_len: int, max_len: int = 25) -> torch.Tensor:
    """1 for real tokens, 0 for padding."""
    mask = torch.zeros(max_len, dtype=torch.bool)
    mask[:seq_len] = True
    return mask


# ---------------------------------------------------------------------------
# 1. MIC Dataset
# ---------------------------------------------------------------------------

class MICDataset(Dataset):
    """
    Columns expected: sequence, value (log10 μg/mL MIC)
    Every sample has:
      - token_ids  : [max_len]  int
      - attn_mask  : [max_len]  bool
      - mic_value  : scalar float (normalised to [0,1])
      - amp_label  : 1  (all MIC peptides are AMPs by definition)
      - source     : "mic"
    """

    def __init__(
        self,
        csv_path: str,
        max_len: int = 25,
        mic_min: float = -2.0,
        mic_max: float = 4.0,
    ):
        df = pd.read_csv(csv_path)
        self.max_len = max_len
        self.mic_min = mic_min
        self.mic_max = mic_max
        self.records: List[Dict] = []

        for _, row in df.iterrows():
            seq = clean_sequence(str(row["sequence"]), max_len)
            if seq is None:
                continue
            mic_raw = float(row["value"])
            mic_norm = np.clip(
                (mic_raw - mic_min) / (mic_max - mic_min), 0.0, 1.0
            )
            self.records.append(
                dict(sequence=seq, mic_norm=mic_norm, mic_raw=mic_raw)
            )

        log.info(f"[MICDataset] {len(self.records)} valid sequences from {csv_path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        seq = r["sequence"]
        return {
            "token_ids":  seq_to_tensor(seq, self.max_len),
            "attn_mask":  attention_mask(len(seq), self.max_len),
            "mic_value":  torch.tensor(r["mic_norm"], dtype=torch.float32),
            "mic_known":  torch.tensor(True),    # True → MIC label available
            "amp_label":  torch.tensor(1.0, dtype=torch.float32),
            "amp_known":  torch.tensor(True),
            "seq_len":    torch.tensor(len(seq), dtype=torch.long),
            "sequence":   seq,
        }


# ---------------------------------------------------------------------------
# 2. AMP Dataset (labelled positive / negative)
# ---------------------------------------------------------------------------

class AMPDataset(Dataset):
    """
    Combines positive (amp_label=1) and negative (amp_label=0) CSV files.
    Columns expected: Name, Sequence
    No MIC values available → mic_known = False.
    """

    def __init__(
        self,
        pos_csv: str,
        neg_csv: str,
        max_len: int = 25,
    ):
        self.max_len = max_len
        self.records: List[Dict] = []

        for csv_path, label in [(pos_csv, 1.0), (neg_csv, 0.0)]:
            df = pd.read_csv(csv_path)
            col = "Sequence" if "Sequence" in df.columns else "sequence"
            for _, row in df.iterrows():
                seq = clean_sequence(str(row[col]), max_len)
                if seq is None:
                    continue
                self.records.append(dict(sequence=seq, amp_label=label))

        log.info(f"[AMPDataset] {len(self.records)} sequences (pos+neg)")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        seq = r["sequence"]
        return {
            "token_ids":  seq_to_tensor(seq, self.max_len),
            "attn_mask":  attention_mask(len(seq), self.max_len),
            "mic_value":  torch.tensor(0.5, dtype=torch.float32),  # placeholder
            "mic_known":  torch.tensor(False),
            "amp_label":  torch.tensor(r["amp_label"], dtype=torch.float32),
            "amp_known":  torch.tensor(True),
            "seq_len":    torch.tensor(len(seq), dtype=torch.long),
            "sequence":   seq,
        }


# ---------------------------------------------------------------------------
# 3. UniProt Dataset (unlabelled diversity sequences)
# ---------------------------------------------------------------------------

class UniProtDataset(Dataset):
    """
    Unlabelled sequences from UniProt with unknown AMP/MIC properties.
    Used for diversity regularisation in latent-AE pre-training.
    Columns: Name, Sequence
    """

    def __init__(self, csv_path: str, max_len: int = 25):
        self.max_len = max_len
        df = pd.read_csv(csv_path)
        col = "Sequence" if "Sequence" in df.columns else "sequence"
        self.records: List[str] = []
        for _, row in df.iterrows():
            seq = clean_sequence(str(row[col]), max_len)
            if seq:
                self.records.append(seq)
        log.info(f"[UniProtDataset] {len(self.records)} sequences from {csv_path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        seq = self.records[idx]
        return {
            "token_ids":  seq_to_tensor(seq, self.max_len),
            "attn_mask":  attention_mask(len(seq), self.max_len),
            "mic_value":  torch.tensor(0.5, dtype=torch.float32),
            "mic_known":  torch.tensor(False),
            "amp_label":  torch.tensor(0.5, dtype=torch.float32),  # unknown → 0.5
            "amp_known":  torch.tensor(False),
            "seq_len":    torch.tensor(len(seq), dtype=torch.long),
            "sequence":   seq,
        }


# ---------------------------------------------------------------------------
# 4. Combined Dataset for Phase-1 (AE pre-training)
# ---------------------------------------------------------------------------

class CombinedDataset(Dataset):
    """Concatenate MIC, AMP, and UniProt datasets with optional sub-sampling."""

    def __init__(
        self,
        datasets: List[Dataset],
        weights: Optional[List[float]] = None,
    ):
        self.datasets = datasets
        # Build flat index → (dataset_idx, local_idx)
        self.index_map: List[Tuple[int, int]] = []
        for d_idx, ds in enumerate(datasets):
            for s_idx in range(len(ds)):
                self.index_map.append((d_idx, s_idx))
        log.info(f"[CombinedDataset] total {len(self.index_map)} samples from {len(datasets)} sources")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict:
        d_idx, s_idx = self.index_map[idx]
        return self.datasets[d_idx][s_idx]


# ---------------------------------------------------------------------------
# 5. Pre-encoded Diffusion Dataset (Phase-2)
# ---------------------------------------------------------------------------

class DiffusionDataset(Dataset):
    """
    Stores pre-computed ESM + AE latents to avoid re-encoding every epoch.
    Latents are saved to disk as .npz files.

    Schema of each record:
        z        : [max_len, latent_dim]  float32  — posterior mean
        attn_mask: [max_len]              bool
        amp_label: scalar  float32  (may be 0.5 if unknown)
        amp_known: scalar  bool
        mic_value: scalar  float32  (normalised, may be 0.5 if unknown)
        mic_known: scalar  bool
    """

    def __init__(self, npz_path: str, latent_scale: float = 1.0):
        data = np.load(npz_path, allow_pickle=True)
        self.z         = torch.from_numpy(data["z"]).float() * latent_scale
        self.attn_mask = torch.from_numpy(data["attn_mask"]).bool()
        self.amp_label = torch.from_numpy(data["amp_label"]).float()
        self.amp_known = torch.from_numpy(data["amp_known"]).bool()
        self.mic_value = torch.from_numpy(data["mic_value"]).float()
        self.mic_known = torch.from_numpy(data["mic_known"]).bool()
        log.info(f"[DiffusionDataset] loaded {len(self.z)} latents from {npz_path}")

    def __len__(self):
        return len(self.z)

    def __getitem__(self, idx: int) -> Dict:
        return {
            "z":          self.z[idx],
            "attn_mask":  self.attn_mask[idx],
            "amp_label":  self.amp_label[idx],
            "amp_known":  self.amp_known[idx],
            "mic_value":  self.mic_value[idx],
            "mic_known":  self.mic_known[idx],
        }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_ae_dataloaders(
    cfg: AMPLDMConfig,
    split: str = "train",
) -> DataLoader:
    """
    Build dataloader for latent-AE training (Phase 1).

    Uses WeightedRandomSampler so that every batch contains a
    representative mix of MIC-labelled, AMP-labelled, and UniProt
    sequences — preventing the rare MIC/AMP samples from being
    drowned out by the large UniProt corpus.

    Target batch composition (configurable via dataset_weights):
        ~25% MIC labelled    (mic_known=True)
        ~25% AMP labelled    (amp_known=True, mic_known=False)
        ~50% UniProt diverse (both unknown)
    """
    max_len = cfg.ae.max_seq_len

    if split == "train":
        mic_ds  = MICDataset(
            cfg.training.mic_data_path, max_len,
            cfg.denoiser.mic_min, cfg.denoiser.mic_max
        )
        amp_ds  = AMPDataset(
            cfg.training.amp_pos_path,
            cfg.training.amp_neg_path,
            max_len
        )
        uni_ds  = UniProtDataset(cfg.training.uniprot_train_path, max_len)
        dataset = CombinedDataset([mic_ds, amp_ds, uni_ds])

        # ── Weighted sampling ──────────────────────────────────────────
        # Assign per-sample weights so each source contributes equally
        # regardless of its raw size.
        #
        # Effective source weights (tune these to taste):
        #   MIC data  → 0.25  (small but high-value)
        #   AMP data  → 0.25  (medium, fully labelled)
        #   UniProt   → 0.50  (large, diversity only)
        #
        # Per-sample weight = source_weight / source_size

        source_weights = [0.25, 0.25, 0.50]
        source_sizes   = [len(mic_ds), len(amp_ds), len(uni_ds)]

        sample_weights: List[float] = []
        for src_idx, (sw, ss) in enumerate(zip(source_weights, source_sizes)):
            per_sample = sw / max(1, ss)
            sample_weights.extend([per_sample] * ss)

        sampler = WeightedRandomSampler(
            weights     = sample_weights,
            num_samples = len(dataset),   # draw N samples per epoch
            replacement = True,
        )

        return DataLoader(
            dataset,
            batch_size  = cfg.training.ae_batch_size,
            sampler     = sampler,         # replaces shuffle=True
            num_workers = cfg.training.num_workers,
            pin_memory  = True,
            drop_last   = True,
        )

    else:
        # Validation: just use UniProt val (no weighting needed)
        uni_val = UniProtDataset(cfg.training.uniprot_val_path, max_len)
        return DataLoader(
            uni_val,
            batch_size  = cfg.training.ae_batch_size,
            shuffle     = False,
            num_workers = cfg.training.num_workers,
            pin_memory  = True,
            drop_last   = False,
        )


def build_diff_dataloader(npz_path: str, cfg: AMPLDMConfig, split: str = "train") -> DataLoader:
    """Build dataloader for diffusion training (Phase 2)."""
    dataset = DiffusionDataset(npz_path, latent_scale=cfg.diffusion.latent_scale)
    return DataLoader(
        dataset,
        batch_size=cfg.training.diff_batch_size,
        shuffle=(split == "train"),
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
