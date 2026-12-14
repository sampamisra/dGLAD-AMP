"""
amp_ldm/models/predictor.py
============================
Dual predictor heads operating on latent vectors for:
  1. AMP classification  → P(AMP | z)  ∈ [0,1]
  2. MIC regression      → MIC value   ∈ ℝ  (normalised 0..1)

Both heads pool across the sequence dimension, then pass through MLP layers.
During DDPM/DDIM sampling they supply gradient guidance:
    ∇_{x_t} log p(y | x_t) ≈ ∇_{x_t} predictor(x_t)
"""

from __future__ import annotations
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from amp_ldm.config import AMPLDMConfig, PredictorConfig


# ---------------------------------------------------------------------------
# Shared MLP block
# ---------------------------------------------------------------------------

def make_mlp(in_dim: int, hidden_dims: List[int], out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Sequence pooling (masked mean)
# ---------------------------------------------------------------------------

def masked_mean_pool(z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    """
    z         : [B, L, D]
    attn_mask : [B, L]  True = real token
    Returns   : [B, D]
    """
    mask = attn_mask.unsqueeze(-1).float()          # [B, L, 1]
    pooled = (z * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
    return pooled


# ---------------------------------------------------------------------------
# AMP Classifier Head
# ---------------------------------------------------------------------------

class AMPClassifierHead(nn.Module):
    """
    Binary classifier: z → P(AMP).
    Output: scalar logit [B] (apply sigmoid for probability).
    """

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        in_dim = cfg.latent_dim * cfg.max_seq_len   # flattened OR pooled
        # We use masked-mean pooling → input dim = latent_dim
        self.mlp = make_mlp(
            in_dim    = cfg.latent_dim,
            hidden_dims = cfg.amp_hidden_dims,
            out_dim   = 1,
            dropout   = cfg.dropout,
        )
        self.norm = nn.LayerNorm(cfg.latent_dim)

    def forward(self, z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Returns raw logit [B, 1]."""
        pooled = masked_mean_pool(z, attn_mask)     # [B, D]
        pooled = self.norm(pooled)
        return self.mlp(pooled)                     # [B, 1]

    def predict_prob(self, z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Returns probability [B, 1] ∈ [0,1]."""
        return torch.sigmoid(self.forward(z, attn_mask))

    def loss(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        labels: torch.Tensor,           # [B]  0 or 1
        known_mask: torch.Tensor,       # [B]  True = label is reliable
    ) -> torch.Tensor:
        """Binary cross-entropy, ignoring samples with unknown labels."""
        logits = self.forward(z, attn_mask).squeeze(-1)   # [B]
        if known_mask.any():
            loss = F.binary_cross_entropy_with_logits(
                logits[known_mask], labels[known_mask]
            )
        else:
            loss = torch.tensor(0.0, device=z.device, requires_grad=True)
        return loss


# ---------------------------------------------------------------------------
# MIC Regression Head
# ---------------------------------------------------------------------------

class MICRegressionHead(nn.Module):
    """
    Scalar regression: z → predicted MIC (normalised 0..1).
    Output: [B, 1].
    """

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        self.mlp = make_mlp(
            in_dim      = cfg.latent_dim,
            hidden_dims = cfg.mic_hidden_dims,
            out_dim     = 1,
            dropout     = cfg.dropout,
        )
        self.norm = nn.LayerNorm(cfg.latent_dim)

    def forward(self, z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Returns predicted MIC value [B, 1] (raw, may be outside [0,1])."""
        pooled = masked_mean_pool(z, attn_mask)
        pooled = self.norm(pooled)
        return self.mlp(pooled)

    def loss(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        targets: torch.Tensor,          # [B]  normalised MIC
        known_mask: torch.Tensor,       # [B]  True = MIC is available
    ) -> torch.Tensor:
        """Huber loss on samples with known MIC."""
        preds = self.forward(z, attn_mask).squeeze(-1)     # [B]
        if known_mask.any():
            loss = F.huber_loss(preds[known_mask], targets[known_mask], delta=0.5)
        else:
            loss = torch.tensor(0.0, device=z.device, requires_grad=True)
        return loss


# ---------------------------------------------------------------------------
# Combined Dual Predictor
# ---------------------------------------------------------------------------

class DualPredictor(nn.Module):
    """
    Wraps both predictor heads.  Used both during training (loss computation)
    and at inference time (gradient guidance during DDPM/DDIM sampling).
    """

    def __init__(self, cfg: AMPLDMConfig):
        super().__init__()
        self.amp_head = AMPClassifierHead(cfg.predictor)
        self.mic_head = MICRegressionHead(cfg.predictor)

        # Loss weights — MIC is rare and noisy, upweight strongly
        self.w_amp = 1.0
        self.w_mic = 5.0     # was 2.0; MIC labels are ~10x rarer than AMP

    def forward(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict with amp_logit, mic_pred for a batch of latents.
        """
        return {
            "amp_logit": self.amp_head(z, attn_mask),   # [B, 1]
            "mic_pred":  self.mic_head(z, attn_mask),   # [B, 1]
        }

    def compute_loss(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        amp_labels: torch.Tensor,
        amp_known: torch.Tensor,
        mic_targets: torch.Tensor,
        mic_known: torch.Tensor,
    ) -> Dict:
        amp_loss = self.amp_head.loss(z, attn_mask, amp_labels, amp_known)
        mic_loss = self.mic_head.loss(z, attn_mask, mic_targets, mic_known)
        total    = self.w_amp * amp_loss + self.w_mic * mic_loss
        return {
            "loss":     total,
            "amp_loss": amp_loss.item(),
            "mic_loss": mic_loss.item(),
        }

    # ------------------------------------------------------------------
    # Gradient guidance for DDPM/DDIM sampling
    # ------------------------------------------------------------------

    def amp_gradient(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        target_amp: float = 1.0,           # 1.0 = generate AMPs
    ) -> torch.Tensor:
        """
        Returns ∇_z  log P(AMP=target | z)  [B, L, D_lat].
        Used as additive perturbation during reverse diffusion.
        """
        with torch.enable_grad():
            z_for_grad = z.detach().requires_grad_(True)
            logit = self.amp_head(z_for_grad, attn_mask)          # [B, 1]
            log_prob = F.logsigmoid(logit if target_amp == 1.0 else -logit).sum()
            grad = torch.autograd.grad(log_prob, z_for_grad)[0]   # [B, L, D_lat]
        return grad.detach()

    def mic_gradient(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
        target_mic: float = 0.0,           # 0.0 → low MIC (potent) ← default
    ) -> torch.Tensor:
        """
        Returns -∇_z  (mic_pred - target)²  [B, L, D_lat].
        Guides diffusion toward a desired MIC value.
        """
        with torch.enable_grad():
            z_for_grad  = z.detach().requires_grad_(True)
            pred        = self.mic_head(z_for_grad, attn_mask)    # [B, 1]
            target_t    = torch.full_like(pred, target_mic)
            neg_mse     = -(pred - target_t).pow(2).sum()
            grad        = torch.autograd.grad(neg_mse, z_for_grad)[0]
        return grad.detach()
