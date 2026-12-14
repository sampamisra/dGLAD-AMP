"""
amp_ldm/models/classifiers.py
==============================
Standalone classifiers pre-trained on their own labelled data
BEFORE the main AE / diffusion training begins.

  AMPClassifier  – binary classifier trained on pos/neg AMP sequences
  MICRegressor   – scalar regressor  trained on MIC-labelled sequences

Both operate directly on ESM-2 embeddings (sequence space),
NOT on latent vectors.  After pre-training they are used in two ways:

  1. Their weights are transferred into the DualPredictor heads inside
     the main AMP-LDM model, giving the AE a warm-started predictor
     that already understands AMP activity and MIC values.

  2. During DDIM/DDPM sampling their gradients provide an additional
     guidance signal in *sequence-space ESM embeddings*, complementing
     the latent-space predictor guidance.

Architecture (shared):
    ESM-2 embeddings [B, L, D_esm]
        → masked mean pool          [B, D_esm]
        → LayerNorm
        → MLP (2–3 hidden layers)
        → output logit / scalar
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Focal loss
# ---------------------------------------------------------------------------

def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    Focal BCE loss for binary classification.
    alpha  : weight on positive class (higher → penalise FN more)
    gamma  : focusing exponent (higher → down-weight easy examples more)
    """
    bce    = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p      = torch.sigmoid(logits)
    p_t    = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * (1.0 - p_t) ** gamma * bce).mean()


# ---------------------------------------------------------------------------
# Shared pooling + MLP backbone
# ---------------------------------------------------------------------------

def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    x    : [B, L, D]
    mask : [B, L]  True = real token
    → [B, D]
    """
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / (m.sum(1) + 1e-8)


class ESMBackbone(nn.Module):
    """
    Shared encoder: ESM embeddings → pooled representation.
    A lightweight projection on top of frozen ESM features.
    """

    def __init__(
        self,
        esm_dim: int = 320,
        proj_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Linear(esm_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        esm_hidden: torch.Tensor,   # [B, L, D_esm]
        attn_mask: torch.Tensor,    # [B, L]
    ) -> torch.Tensor:              # [B, proj_dim]
        pooled = masked_mean(esm_hidden, attn_mask)
        return self.proj(pooled)


# ---------------------------------------------------------------------------
# Residue-aware attention pooling
# ---------------------------------------------------------------------------

class ResidueAttentionPool(nn.Module):
    """
    A single learnable query attends over per-residue ESM features.
    Returns a context vector [B, D] that focuses on AMP-relevant positions.
    """

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True, dropout=0.0
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x    : [B, L, D]
        mask : [B, L]  True = real token
        → [B, D]
        """
        B = x.size(0)
        q = self.query.expand(B, -1, -1)          # [B, 1, D]
        key_padding_mask = ~mask                   # True = ignore (MHA convention)
        out, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask)
        return self.norm(out.squeeze(1))            # [B, D]


# ---------------------------------------------------------------------------
# Dual-pooling backbone for AMP Classifier
# ---------------------------------------------------------------------------

class AMPClassifierBackbone(nn.Module):
    """
    Concatenates residue-aware attention pooling + masked mean pooling,
    then projects to proj_dim.  Input dim: 2 * esm_dim → proj_dim.
    """

    def __init__(
        self,
        esm_dim: int = 320,
        proj_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_norm   = nn.LayerNorm(esm_dim)
        self.attn_pool = ResidueAttentionPool(esm_dim, num_heads=4)
        self.proj = nn.Sequential(
            nn.Linear(2 * esm_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        esm_hidden: torch.Tensor,   # [B, L, D_esm]
        attn_mask: torch.Tensor,    # [B, L]
    ) -> torch.Tensor:              # [B, proj_dim]
        h      = self.in_norm(esm_hidden)
        mean_h = masked_mean(h, attn_mask)               # [B, D]
        attn_h = self.attn_pool(h, attn_mask)            # [B, D]
        return self.proj(torch.cat([mean_h, attn_h], dim=-1))   # [B, proj_dim]


# ---------------------------------------------------------------------------
# LSTM backbone on top of ESM embeddings  (mirrors existing NoConvAmpClassifier)
# ---------------------------------------------------------------------------

class AMPLSTMBackbone(nn.Module):
    """
    ESM hidden states → BiLSTM → MaxPool1d → LSTM → proj
    Mirrors the existing NoConvAmpClassifier structure but on ESM features.
    """

    def __init__(
        self,
        esm_dim: int = 320,
        lstm1_hidden: int = 64,
        lstm2_hidden: int = 100,
        pool_kernel: int = 5,
        proj_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_norm  = nn.LayerNorm(esm_dim)
        self.lstm1    = nn.LSTM(esm_dim, lstm1_hidden, batch_first=True,
                                bidirectional=True, dropout=0.0)
        self.pool     = nn.MaxPool1d(pool_kernel)
        self.lstm2    = nn.LSTM(lstm1_hidden * 2, lstm2_hidden, batch_first=True,
                                dropout=0.0)
        self.proj     = nn.Sequential(
            nn.Linear(lstm2_hidden, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        esm_hidden: torch.Tensor,   # [B, L, D_esm]
        attn_mask:  torch.Tensor,   # [B, L]
    ) -> torch.Tensor:              # [B, proj_dim]
        h = self.in_norm(esm_hidden)
        h, _ = self.lstm1(h)                              # [B, L, 2*lstm1_hidden]
        # zero out padded positions so they don't affect max pooling
        h = h * attn_mask.unsqueeze(-1).float()
        h = h.permute(0, 2, 1)                           # [B, 2*lstm1_hidden, L]
        h = self.pool(h)                                  # [B, 2*lstm1_hidden, L']
        h = h.permute(0, 2, 1)               # [B, L', 2*lstm1_hidden]
        _, (hn, _) = self.lstm2(h)            # hn: [1, B, lstm2_hidden]
        return self.proj(hn[-1])              # [B, proj_dim]


# ---------------------------------------------------------------------------
# AMP LSTM Classifier  (drop-in replacement for AMPClassifier)
# ---------------------------------------------------------------------------

class AMPLSTMClassifier(nn.Module):
    """
    Binary AMP classifier using BiLSTM on top of frozen ESM-2 embeddings.
    Same interface as AMPClassifier.
    """

    def __init__(
        self,
        esm_dim:     int   = 320,
        lstm1_hidden: int  = 64,
        lstm2_hidden: int  = 100,
        pool_kernel:  int  = 5,
        proj_dim:     int  = 256,
        dropout:      float = 0.2,
        loss_type:    str  = "weighted_bce",
        pos_weight:   float = 2.0,
        focal_alpha:  float = 0.75,
        focal_gamma:  float = 2.0,
    ):
        super().__init__()
        self.loss_type   = loss_type
        self.pos_weight  = pos_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.backbone = AMPLSTMBackbone(
            esm_dim, lstm1_hidden, lstm2_hidden, pool_kernel, proj_dim, dropout
        )
        self.head = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, esm_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(esm_hidden, attn_mask))

    def predict_prob(self, esm_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(esm_hidden, attn_mask))

    def loss(
        self,
        esm_hidden: torch.Tensor,
        attn_mask:  torch.Tensor,
        labels:     torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> torch.Tensor:
        logits = self.forward(esm_hidden, attn_mask).squeeze(-1)
        smooth = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
        if self.loss_type == "focal":
            return focal_bce_with_logits(logits, smooth, self.focal_alpha, self.focal_gamma)
        elif self.loss_type == "weighted_bce":
            pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, smooth, pos_weight=pw)
        else:
            return F.binary_cross_entropy_with_logits(logits, smooth)


# ---------------------------------------------------------------------------
# AMP Classifier
# ---------------------------------------------------------------------------

class AMPClassifier(nn.Module):
    """
    Binary classifier: AMP (1) vs non-AMP (0).

    Training data
    ─────────────
    Positive : unlabelled_positive.csv  (DRAMP — confirmed AMPs)
    Negative : unlabelled_negative.csv  (SwissProt non-AMPs)

    Input  : ESM-2 embeddings [B, L, D_esm]
    Output : logit [B, 1]  (sigmoid → probability)
    """

    def __init__(
        self,
        esm_dim: int = 320,
        proj_dim: int = 256,
        dropout: float = 0.2,
        loss_type: str = "focal",       # "focal" | "weighted_bce" | "bce"
        pos_weight: float = 2.0,        # multiplier on positive class for weighted_bce
        focal_alpha: float = 0.75,      # positive-class balance weight for focal loss
        focal_gamma: float = 2.0,       # focusing exponent for focal loss
    ):
        super().__init__()
        self.loss_type   = loss_type
        self.pos_weight  = pos_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.backbone = AMPClassifierBackbone(esm_dim, proj_dim, dropout)
        self.head = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns raw logit [B, 1]."""
        h = self.backbone(esm_hidden, attn_mask)
        return self.head(h)

    def predict_prob(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns probability [B, 1] ∈ [0, 1]."""
        return torch.sigmoid(self.forward(esm_hidden, attn_mask))

    def loss(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
        labels: torch.Tensor,       # [B]  0.0 or 1.0
        label_smoothing: float = 0.1,
    ) -> torch.Tensor:
        logits = self.forward(esm_hidden, attn_mask).squeeze(-1)
        # Apply label smoothing: shift targets away from hard 0/1
        smooth_labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
        if self.loss_type == "focal":
            return focal_bce_with_logits(
                logits, smooth_labels, alpha=self.focal_alpha, gamma=self.focal_gamma
            )
        elif self.loss_type == "weighted_bce":
            pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, smooth_labels, pos_weight=pw)
        else:
            return F.binary_cross_entropy_with_logits(logits, smooth_labels)

    # ------------------------------------------------------------------
    def get_mlp_state(self) -> Dict[str, torch.Tensor]:
        """
        Extract backbone + head weights for transfer into DualPredictor.
        Called after pre-training to warm-start the latent-space predictor.
        """
        return {
            "backbone": self.backbone.state_dict(),
            "head":     self.head.state_dict(),
        }


# ---------------------------------------------------------------------------
# MIC Regressor
# ---------------------------------------------------------------------------

class MICRegressor(nn.Module):
    """
    Scalar regression: predicted MIC value (log₁₀ μg/mL, normalised 0-1).

    Training data
    ─────────────
    mic_data.csv  (GRAMPA — 4,546 sequences with measured MIC values)

    Input  : ESM-2 embeddings [B, L, D_esm]
    Output : scalar [B, 1]  (normalised MIC, raw output may exceed [0,1])

    Loss   : Huber loss (robust to outlier MIC values)
    """

    def __init__(
        self,
        esm_dim: int = 320,
        proj_dim: int = 256,
        dropout: float = 0.2,
        mic_min: float = -2.0,
        mic_max: float = 4.0,
    ):
        super().__init__()
        self.mic_min = mic_min
        self.mic_max = mic_max

        self.backbone = ESMBackbone(esm_dim, proj_dim, dropout)

        # Regression head: continuous normalised MIC value
        self.head = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # Activity head: binary (MIC <= 10^1.5 = 32 ug/mL) -> active
        self.activity_head = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns normalised MIC prediction [B, 1]."""
        h = self.backbone(esm_hidden, attn_mask)
        return self.head(h)

    def activity_logit(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns raw logit for activity head [B, 1]. Sigmoid -> P(active)."""
        h = self.backbone(esm_hidden, attn_mask)
        return self.activity_head(h)

    def predict_log10(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns de-normalised MIC in log₁₀ μg/mL [B, 1]."""
        norm = self.forward(esm_hidden, attn_mask)
        return norm * (self.mic_max - self.mic_min) + self.mic_min

    def loss(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
        targets: torch.Tensor,      # [B]  normalised MIC
    ) -> torch.Tensor:
        preds = self.forward(esm_hidden, attn_mask).squeeze(-1)
        return F.huber_loss(preds, targets, delta=0.3)

    def get_mlp_state(self) -> Dict[str, torch.Tensor]:
        """Extract weights for transfer into DualPredictor."""
        return {
            "backbone": self.backbone.state_dict(),
            "head":     self.head.state_dict(),
        }
