"""
amp_ldm/models/external_guidance.py
=====================================
Wraps standalone pretrained sequence-level classifiers
(NoConvAmpClassifier and VeltriNet) for differentiable gradient
guidance during latent diffusion sampling.

Pipeline (per step):
    z  [B, L, D_lat]
    → latent_ae.decode(z)         → logits [B, L, 23]
    → extract AA channels [3:23]  → [B, L, 20]
    → softmax + prepend PAD dim   → x_soft [B, L, 21]
    → pretrained model (soft path)
    → score → grad w.r.t. z
"""

from __future__ import annotations
import logging
from typing import Callable

import torch
import torch.nn as nn

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AMP classifier architecture  (mirrors scripts/train_amp_classifier.py)
# ---------------------------------------------------------------------------

VOCAB_SIZE_AMP = 21   # 0=PAD, 1-20=ACDEFGHIKLMNPQRSTVWY
EMBED_DIM_AMP  = 128
LSTM1_HIDDEN   = 64
LSTM2_HIDDEN   = 100
POOL_KERNEL    = 5
LSTM_DROPOUT   = 0.1


class NoConvAmpClassifier(nn.Module):
    """Embedding → LSTM(64) → MaxPool1d(5) → LSTM(100) → Dense(sigmoid)"""

    def __init__(self):
        super().__init__()
        self.embedding  = nn.Embedding(VOCAB_SIZE_AMP, EMBED_DIM_AMP, padding_idx=0)
        self.lstm1      = nn.LSTM(EMBED_DIM_AMP, LSTM1_HIDDEN, batch_first=True,
                                  dropout=LSTM_DROPOUT)
        self.pool       = nn.MaxPool1d(POOL_KERNEL)
        self.lstm2      = nn.LSTM(LSTM1_HIDDEN, LSTM2_HIDDEN, batch_first=True,
                                  dropout=LSTM_DROPOUT)
        self.fc         = nn.Linear(LSTM2_HIDDEN, 1)
        self.dense_emb  = nn.Linear(VOCAB_SIZE_AMP, EMBED_DIM_AMP, bias=False)

    def forward_soft(self, x_soft: torch.Tensor) -> torch.Tensor:
        """
        Differentiable forward through soft token probabilities.

        Parameters
        ----------
        x_soft : [B, L, 21]  float tensor (0-col = PAD, cols 1-20 = AA probs)

        Returns
        -------
        prob : [B, 1]  AMP probability (sigmoid output)
        """
        x = self.dense_emb(x_soft)                              # [B, L, 128]
        x1, _ = self.lstm1(x)                                   # [B, L, 64]
        x1 = self.pool(x1.permute(0, 2, 1)).permute(0, 2, 1)   # [B, L//5, 64]
        _, (h, _) = self.lstm2(x1)
        return torch.sigmoid(self.fc(h[-1]))                     # [B, 1]


# ---------------------------------------------------------------------------
# MIC regressor architecture  (mirrors scripts/train_mic_regressor.py)
# ---------------------------------------------------------------------------

VOCAB_SIZE_MIC = 21   # 0=PAD, 1-20=ACDEFGHIKLMNPQRSTVWY


class VeltriNet(nn.Module):
    """Emb(21,128) → Conv1d(64,k=16) → MaxPool(5) → LSTM(100) → Dense(linear)"""

    def __init__(self):
        super().__init__()
        self.emb  = nn.Embedding(VOCAB_SIZE_MIC, 128, padding_idx=0)
        self.conv = nn.Conv1d(128, 64, kernel_size=16, padding=16 // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(5)
        self.lstm = nn.LSTM(64, 100, batch_first=True, dropout=0.1)
        self.fc   = nn.Linear(100, 1)

    def forward_soft(self, x_soft: torch.Tensor) -> torch.Tensor:
        """
        Differentiable forward through soft token probabilities.

        Parameters
        ----------
        x_soft : [B, L, 21]  float tensor (0-col = PAD, cols 1-20 = AA probs)

        Returns
        -------
        pred : [B]  raw MIC prediction (linear output, same scale as training labels)
        """
        # Soft embedding lookup: x_soft @ emb.weight  (differentiable)
        x = (x_soft @ self.emb.weight).transpose(1, 2)   # [B, 128, L]
        x = self.pool(self.relu(self.conv(x)))             # [B, 64, L']
        x = x.transpose(1, 2)                              # [B, L', 64]
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1]).squeeze(-1)                 # [B]


# ---------------------------------------------------------------------------
# ExternalPredictor
# ---------------------------------------------------------------------------

# Indices in AE vocab (size 23) that correspond to the 20 standard AAs.
# AE: 0=<pad>, 1=<mask>, 2=<unk>, 3-22 = ACDEFGHIKLMNPQRSTVWY
# Pretrained models: 0=PAD, 1-20 = ACDEFGHIKLMNPQRSTVWY  (same AA order)
_AE_AA_START = 3   # first AA index in the AE vocab


class ExternalPredictor(nn.Module):
    """
    Gradient-guidance predictor backed by standalone pretrained models.

    Parameters
    ----------
    decoder     : callable  latent_ae.decode(z, attn_mask) → logits [B,L,23]
    amp_model   : NoConvAmpClassifier  (weights loaded from checkpoint)
    mic_model   : VeltriNet            (weights loaded from checkpoint)
    """

    def __init__(
        self,
        decoder: Callable,
        amp_model: NoConvAmpClassifier,
        mic_model: VeltriNet,
    ):
        super().__init__()
        self.decoder   = decoder
        self.amp_model = amp_model
        self.mic_model = mic_model

    # ------------------------------------------------------------------
    # shared helper: z → soft token probs [B, L, 21]
    # ------------------------------------------------------------------

    def _z_to_soft(self, z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        logits   = self.decoder(z, attn_mask)          # [B, L, 23]
        aa_logits = logits[..., _AE_AA_START:]         # [B, L, 20]
        aa_probs  = torch.softmax(aa_logits, dim=-1)   # [B, L, 20]
        real_mask = attn_mask.unsqueeze(-1).to(dtype=aa_probs.dtype, device=z.device)
        aa_probs = aa_probs * real_mask
        pad_col = 1.0 - real_mask
        return torch.cat([pad_col, aa_probs], dim=-1)  # [B, L, 21]

    # ------------------------------------------------------------------
    # AMP gradient guidance
    # ------------------------------------------------------------------

    def amp_gradient(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        target_amp: float = 1.0,
    ) -> torch.Tensor:
        """
        Returns ∇_z log P(AMP=target | z)  [B, L, D_lat].
        Gradient flows: z → decoder → softmax → NoConvAmpClassifier.
        """
        self.amp_model.eval()
        with torch.enable_grad():
            z_for_grad = z.detach().requires_grad_(True)
            x_soft     = self._z_to_soft(z_for_grad, attn_mask)   # [B, L, 21]
            prob       = self.amp_model.forward_soft(x_soft)       # [B, 1]
            if target_amp == 1.0:
                log_prob = torch.log(prob + 1e-8).sum()
            else:
                log_prob = torch.log(1.0 - prob + 1e-8).sum()
            grad = torch.autograd.grad(log_prob, z_for_grad)[0]
        return grad.detach()

    # ------------------------------------------------------------------
    # MIC gradient guidance
    # ------------------------------------------------------------------

    def mic_gradient(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        target_mic: float = 0.0,
    ) -> torch.Tensor:
        """
        Returns -∇_z (mic_pred - target)²  [B, L, D_lat].
        Gradient flows: z → decoder → softmax → VeltriNet.
        """
        self.mic_model.eval()
        with torch.enable_grad():
            z_for_grad = z.detach().requires_grad_(True)
            x_soft     = self._z_to_soft(z_for_grad, attn_mask)   # [B, L, 21]
            pred       = self.mic_model.forward_soft(x_soft)       # [B]
            target_t   = torch.full_like(pred, target_mic)
            neg_mse    = -(pred - target_t).pow(2).sum()
            grad       = torch.autograd.grad(neg_mse, z_for_grad)[0]
        return grad.detach()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_external_predictor(
    decoder: Callable,
    amp_ckpt: str,
    mic_ckpt: str,
    device: str | torch.device = "cpu",
) -> ExternalPredictor:
    """
    Load pretrained AMP and MIC models from checkpoints and return
    an ExternalPredictor ready for gradient guidance.

    Parameters
    ----------
    decoder   : latent_ae.decode  (callable, not a nn.Module copy)
    amp_ckpt  : path to NoConvAmpClassifier state-dict
                (e.g. model_B_fixed_same_eval/amp_classifier_modelB_final.pt)
    mic_ckpt  : path to VeltriNet state-dict
                (e.g. model_mic_regression/mic_regressor_best.pt)
    device    : torch device
    """
    amp_model = NoConvAmpClassifier()
    amp_model.load_state_dict(torch.load(amp_ckpt, map_location=device, weights_only=True))
    amp_model.to(device).eval()
    log.info(f"Loaded AMP classifier from {amp_ckpt}")

    mic_model = VeltriNet()
    mic_model.load_state_dict(torch.load(mic_ckpt, map_location=device, weights_only=True))
    mic_model.to(device).eval()
    log.info(f"Loaded MIC regressor from {mic_ckpt}")

    return ExternalPredictor(decoder, amp_model, mic_model)
