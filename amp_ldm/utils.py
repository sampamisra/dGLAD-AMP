"""
amp_ldm/utils.py
================
Shared utilities: sequence metrics, reproducibility helpers,
logging setup, checkpoint management.
"""

from __future__ import annotations
import logging
import os
import random
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Sequence-level metrics
# ---------------------------------------------------------------------------

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")

def is_valid_sequence(seq: str, min_len: int = 4, max_len: int = 200) -> bool:
    """Check if sequence contains only canonical amino acids and is within length bounds."""
    if not seq or len(seq) < min_len or len(seq) > max_len:
        return False
    return all(aa in AA_SET for aa in seq.upper())


def filter_valid(sequences: List[str], min_len: int = 4, max_len: int = 200) -> List[str]:
    return [s for s in sequences if is_valid_sequence(s, min_len, max_len)]


def charge_at_ph7(seq: str) -> float:
    """Approximate net charge at pH 7.0."""
    seq = seq.upper()
    pos = seq.count("K") + seq.count("R") + seq.count("H") * 0.1
    neg = seq.count("D") + seq.count("E")
    return pos - neg


def hydrophobicity(seq: str) -> float:
    """Mean Kyte-Doolittle hydrophobicity score."""
    kd = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
          "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
          "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
          "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
    scores = [kd.get(aa, 0.0) for aa in seq.upper()]
    return sum(scores) / max(1, len(scores))


def amphipathicity(seq: str) -> float:
    """
    Estimate helical amphipathicity using hydrophobic moment
    (Eisenberg et al., 1982) for an α-helix (100° per residue).
    """
    kd = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
          "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
          "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
          "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
    angle_step = 100.0  # degrees per residue for α-helix
    angle_rad  = np.deg2rad(angle_step)
    hx, hy = 0.0, 0.0
    for i, aa in enumerate(seq.upper()):
        h = kd.get(aa, 0.0)
        theta = i * angle_rad
        hx += h * np.cos(theta)
        hy += h * np.sin(theta)
    moment = np.sqrt(hx**2 + hy**2) / max(1, len(seq))
    return float(moment)


def sequence_identity(seq_a: str, seq_b: str) -> float:
    """Pairwise sequence identity (shorter aligned to longer)."""
    L = max(len(seq_a), len(seq_b))
    if L == 0:
        return 1.0
    matches = sum(a == b for a, b in zip(seq_a, seq_b))
    return matches / L


def novelty_vs_training(
    generated: List[str],
    training: List[str],
    threshold: float = 0.8,
) -> float:
    """
    Fraction of generated sequences with <threshold identity to any training sequence.
    """
    training_set = set(training)
    novel = 0
    for gen in generated:
        if gen in training_set:
            continue
        max_id = max(
            (sequence_identity(gen, tr) for tr in training_set),
            default=0.0,
        )
        if max_id < threshold:
            novel += 1
    return novel / max(1, len(generated))


def batch_sequence_stats(sequences: List[str]) -> Dict:
    """Compute a suite of biophysical properties for a list of sequences."""
    valid = filter_valid(sequences)
    if not valid:
        return {}
    charges     = [charge_at_ph7(s)   for s in valid]
    hydros      = [hydrophobicity(s)   for s in valid]
    amphi       = [amphipathicity(s)   for s in valid]
    lengths     = [len(s)              for s in valid]

    return {
        "n_valid":          len(valid),
        "validity":         len(valid) / len(sequences),
        "uniqueness":       len(set(valid)) / len(valid),
        "mean_length":      np.mean(lengths),
        "mean_charge":      np.mean(charges),
        "mean_hydro":       np.mean(hydros),
        "mean_amphipathic": np.mean(amphi),
        "frac_cationic":    sum(c > 2 for c in charges) / len(charges),
    }


# ---------------------------------------------------------------------------
# Learning-rate warmup (manual, no scheduler dependency)
# ---------------------------------------------------------------------------

def linear_warmup(step: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    return base_lr


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    val_loss: float,
    cfg=None,
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch":     epoch,
            "step":      step,
            "val_loss":  val_loss,
            "cfg":       cfg,
        },
        path,
    )
    log.info(f"Checkpoint saved → {path} (epoch {epoch}, val_loss={val_loss:.4f})")


def load_checkpoint(path: str, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    log.info(
        f"Loaded checkpoint from {path} "
        f"(epoch {ckpt.get('epoch','?')}, val_loss={ckpt.get('val_loss','?')})"
    )
    return ckpt


# ---------------------------------------------------------------------------
# Moving average (for EMA of model weights)
# ---------------------------------------------------------------------------

class EMA:
    """
    Exponential Moving Average of model parameters.
    Use EMA weights for generation; train the base model normally.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self._register(model)

    def _register(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name]
                    + (1.0 - self.decay) * param.data
                )

    def apply(self, model: torch.nn.Module):
        """Copy EMA weights into model (for inference)."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def restore(self, model: torch.nn.Module, original: Dict):
        """Restore original weights after EMA inference."""
        for name, param in model.named_parameters():
            if name in original:
                param.data.copy_(original[name])

    def save_state(self, path: str):
        torch.save(self.shadow, path)

    def load_state(self, path: str):
        self.shadow = torch.load(path, map_location="cpu")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Optional[str] = None, level: int = logging.INFO):
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(
            logging.FileHandler(os.path.join(log_dir, "train.log"))
        )
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
