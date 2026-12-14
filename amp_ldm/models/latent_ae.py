"""
amp_ldm/models/latent_ae.py
============================
Transformer-based Variational Autoencoder operating on ESM embeddings.

  Encoder  : ESM embeddings [B, L, D_esm]  →  (μ, log-σ²)  [B, L, D_lat]
  Sampler  : reparameterisation trick       →  z             [B, L, D_lat]
  Decoder  : z [B, L, D_lat]               →  logits        [B, L, vocab_size]

The latent z is the "working space" for the downstream diffusion model.
Training objective:
    L = L_recon (cross-entropy) + β * L_KL (standard normal prior)
"""

from __future__ import annotations
import math
import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from amp_ldm.config import AMPLDMConfig, VOCAB_SIZE, PAD_IDX

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Positional encoding (sinusoidal)
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    def __init__(self, dim: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # [1, max_len, dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class LatentEncoder(nn.Module):
    """
    Projects ESM embeddings to a per-position latent (μ, log-σ²).
    Uses a shallow transformer encoder for contextual aggregation before
    projecting to the low-dimensional latent space.
    """

    def __init__(
        self,
        esm_dim: int,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        max_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Project ESM dim → hidden dim
        self.input_proj = nn.Linear(esm_dim, hidden_dim)
        self.pe = SinusoidalPE(hidden_dim, max_len, dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,      # pre-LN is more stable
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # μ and log-σ² projections
        self.mu_proj     = nn.Linear(hidden_dim, latent_dim)
        self.logvar_proj = nn.Linear(hidden_dim, latent_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.mu_proj.weight)
        nn.init.zeros_(self.mu_proj.bias)
        nn.init.zeros_(self.logvar_proj.weight)
        nn.init.constant_(self.logvar_proj.bias, -4.0)   # start with small σ

    def forward(
        self,
        esm_hidden: torch.Tensor,        # [B, L, D_esm]
        attn_mask: torch.Tensor,         # [B, L]  True = real token
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (μ, log-σ²) each of shape [B, L, D_lat]."""
        h = self.pe(self.input_proj(esm_hidden))
        # TransformerEncoder expects src_key_padding_mask where True means IGNORE
        pad_mask = ~attn_mask                          # [B, L] True = padding
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        return self.mu_proj(h), self.logvar_proj(h)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class LatentDecoder(nn.Module):
    """
    Decodes per-position latent vectors back to amino-acid logits.
    Architecture: linear upsample → transformer decoder → vocab projection.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        max_len: int,
        vocab_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.pe = SinusoidalPE(hidden_dim, max_len, dropout)

        # Standard (self-attention only) transformer encoder as decoder
        # (the "memory" is just the latent itself, no cross-attention needed)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(dec_layer, num_layers=num_layers)

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        z: torch.Tensor,            # [B, L, D_lat]
        attn_mask: torch.Tensor,    # [B, L]
    ) -> torch.Tensor:
        """Returns logits [B, L, vocab_size]."""
        h = self.pe(self.input_proj(z))
        pad_mask = ~attn_mask
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        return self.out_proj(self.out_norm(h))


# ---------------------------------------------------------------------------
# Full VAE
# ---------------------------------------------------------------------------

class PeptideLatentAE(nn.Module):
    """
    ESM-based Peptide Variational Autoencoder.

    forward() → returns a dict with:
        z        : [B, L, D_lat]   sampled latent
        mu       : [B, L, D_lat]
        logvar   : [B, L, D_lat]
        logits   : [B, L, vocab_size]
        loss     : scalar
        loss_dict: {recon, kl}
    """

    def __init__(self, cfg: AMPLDMConfig):
        super().__init__()
        ae = cfg.ae

        self.encoder = LatentEncoder(
            esm_dim    = ae.esm_dim,
            latent_dim = ae.latent_dim,
            hidden_dim = ae.encoder_hidden,
            num_layers = ae.encoder_layers,
            num_heads  = ae.encoder_heads,
            max_len    = ae.max_seq_len,
            dropout    = ae.dropout,
        )
        self.decoder = LatentDecoder(
            latent_dim = ae.latent_dim,
            hidden_dim = ae.decoder_hidden,
            num_layers = ae.decoder_layers,
            num_heads  = ae.decoder_heads,
            max_len    = ae.max_seq_len,
            vocab_size = VOCAB_SIZE,
            dropout    = ae.dropout,
        )

        self.kl_weight      = ae.kl_weight
        self.kl_anneal_steps = ae.kl_anneal_steps
        self._step          = 0        # updated externally or via step()

    # ------------------------------------------------------------------
    def encode(
        self,
        esm_hidden: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z, mu, logvar)."""
        mu, logvar = self.encoder(esm_hidden, attn_mask)
        z = self._reparameterise(mu, logvar)
        return z, mu, logvar

    def decode(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns logits [B, L, vocab_size]."""
        return self.decoder(z, attn_mask)

    # ------------------------------------------------------------------
    def forward(
        self,
        esm_hidden: torch.Tensor,          # [B, L, D_esm]
        attn_mask: torch.Tensor,           # [B, L]
        token_ids: torch.Tensor,           # [B, L]  ground-truth tokens
        step: Optional[int] = None,
    ) -> Dict:
        if step is not None:
            self._step = step

        z, mu, logvar = self.encode(esm_hidden, attn_mask)
        logits = self.decode(z, attn_mask)

        # ── Reconstruction loss (cross-entropy, ignore padding) ──────────
        B, L, V = logits.shape
        loss_recon = F.cross_entropy(
            logits.reshape(B * L, V),
            token_ids.reshape(B * L),
            ignore_index=PAD_IDX,
        )

        # ── KL divergence  ───────────────────────────────────────────────
        # KL( q(z|x) || N(0,I) ) summed over latent dims, mean over real tokens
        kl_per_pos = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        real_token_count = attn_mask.float().sum() + 1e-8
        kl_loss = (kl_per_pos * attn_mask.unsqueeze(-1)).sum() / real_token_count

        # ── KL annealing (linear ramp) ───────────────────────────────────
        beta = min(1.0, self._step / max(1, self.kl_anneal_steps)) * self.kl_weight
        loss = loss_recon + beta * kl_loss

        return {
            "z":         z,
            "mu":        mu,
            "logvar":    logvar,
            "logits":    logits,
            "loss":      loss,
            "loss_dict": {"recon": loss_recon.item(), "kl": kl_loss.item()},
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _reparameterise(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not mu.requires_grad:
            return mu    # deterministic during pure inference
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reconstruct_sequences(
        self,
        z: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> list[str]:
        """Greedy-decode latent z back to amino acid sequences."""
        from amp_ldm.config import IDX_TO_AA
        logits = self.decode(z, attn_mask)              # [B, L, V]
        ids    = logits.argmax(dim=-1).cpu().tolist()   # [B, L]
        lengths = attn_mask.sum(dim=-1).cpu().tolist()  # [B]  actual length per sample
        seqs = []
        for seq_ids, length in zip(ids, lengths):
            aa_list = [
                IDX_TO_AA.get(i, "?")
                for i in seq_ids[:int(length)]
            ]
            seqs.append("".join(aa for aa in aa_list if aa not in ("<pad>", "<mask>", "<unk>", "?")))
        return seqs
