"""
amp_ldm/models/denoiser.py
===========================
Conditional Transformer Denoiser for latent diffusion.

Architecture
────────────
Input  : noisy latent  x_t  [B, L, D_lat]
         timestep       t   [B]  (integer 0..T-1)
         AMP condition  c_a [B]  (float 0/1 or dropout token)
         MIC condition  c_m [B]  (float normalised 0..1 or dropout token)

Each transformer layer uses Adaptive Layer Normalisation (AdaLN):
    h ← h * (1 + scale) + shift
where scale/shift are learned linear projections of a fused condition embedding:
    cond_emb = MLP( time_emb || amp_emb || mic_emb )

Output : predicted noise  ε̂   [B, L, D_lat]

Classifier-Free Guidance (CFG)
────────────────────────────────
During training, conditions are randomly dropped:
  - Drop AMP  → replace amp label with learnable NULL token
  - Drop MIC  → replace mic value  with learnable NULL token
  - Drop both → both replaced simultaneously

During inference, CFG combines conditional and unconditional predictions.
"""

from __future__ import annotations
import math
import os
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from amp_ldm.config import AMPLDMConfig, DenoiserConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sinusoidal timestep embedding (same as DDPM / Stable Diffusion)
# ---------------------------------------------------------------------------

def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """
    timesteps : [B]  integers
    Returns   : [B, dim]
    """
    assert dim % 2 == 0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device).float() / half
    )
    args  = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb   = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb


# ---------------------------------------------------------------------------
# Condition Embedder
# ---------------------------------------------------------------------------

class ConditionEmbedder(nn.Module):
    """
    Fuses timestep, AMP label, and MIC value into a single conditioning vector
    used by AdaLN layers throughout the denoiser.

    The NULL tokens for CFG are learnable embeddings; they replace the
    real condition when it is dropped.
    """

    def __init__(self, cfg: DenoiserConfig):
        super().__init__()
        d_t   = cfg.time_embed_dim
        d_a   = cfg.amp_embed_dim
        d_m   = cfg.mic_embed_dim
        d_out = cfg.hidden_dim

        # ── Timestep ────────────────────────────────────────────────────
        self.time_mlp = nn.Sequential(
            nn.Linear(d_t, d_t * 2),
            nn.SiLU(),
            nn.Linear(d_t * 2, d_t),
        )

        # ── AMP label  ──────────────────────────────────────────────────
        # 0 = non-AMP, 1 = AMP, 0.5 = unknown; project scalar → embedding
        self.amp_proj = nn.Linear(1, d_a)
        self.amp_null = nn.Parameter(torch.zeros(d_a))   # learnable NULL

        # ── MIC value  ──────────────────────────────────────────────────
        self.mic_proj = nn.Linear(1, d_m)
        self.mic_null = nn.Parameter(torch.zeros(d_m))   # learnable NULL

        # ── Fusion MLP ──────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.LayerNorm(d_t + d_a + d_m),
            nn.Linear(d_t + d_a + d_m, d_out * 2),
            nn.SiLU(),
            nn.Linear(d_out * 2, d_out),
        )

        self.time_dim = d_t

    def forward(
        self,
        t: torch.Tensor,                 # [B]   int timestep
        amp_cond: torch.Tensor,          # [B]   float 0/1
        mic_cond: torch.Tensor,          # [B]   float 0..1
        amp_mask: torch.Tensor,          # [B]   bool True=use condition
        mic_mask: torch.Tensor,          # [B]   bool True=use condition
    ) -> torch.Tensor:
        """Returns condition embedding [B, hidden_dim]."""
        # Timestep embedding
        t_emb = sinusoidal_embedding(t, self.time_dim)     # [B, d_t]
        t_emb = self.time_mlp(t_emb)

        # AMP embedding (replace with NULL where dropped)
        a_emb = self.amp_proj(amp_cond.unsqueeze(-1))      # [B, d_a]
        a_emb = torch.where(
            amp_mask.unsqueeze(-1).expand_as(a_emb),
            a_emb,
            self.amp_null.unsqueeze(0).expand_as(a_emb),
        )

        # MIC embedding (replace with NULL where dropped)
        m_emb = self.mic_proj(mic_cond.unsqueeze(-1))      # [B, d_m]
        m_emb = torch.where(
            mic_mask.unsqueeze(-1).expand_as(m_emb),
            m_emb,
            self.mic_null.unsqueeze(0).expand_as(m_emb),
        )

        fused = torch.cat([t_emb, a_emb, m_emb], dim=-1)  # [B, d_t+d_a+d_m]
        return self.fusion(fused)                           # [B, hidden_dim]


# ---------------------------------------------------------------------------
# AdaLN-conditioned Transformer layer
# ---------------------------------------------------------------------------

class AdaLNTransformerLayer(nn.Module):
    """
    Pre-norm Transformer encoder layer where LayerNorm is replaced by
    Adaptive LayerNorm conditioned on an external vector.

    Modulation: h ← (1 + scale) * LN(h) + shift
    where scale, shift = chunk( Linear(cond), 2 )  applied per-sublayer.
    """

    def __init__(self, hidden_dim: int, num_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        ff_dim = hidden_dim * ff_mult
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        # 4 modulation vectors: scale_attn, shift_attn, scale_ff, shift_ff
        self.mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 4 * hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,              # [B, L, D]
        cond: torch.Tensor,           # [B, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, L] True=ignore
    ) -> torch.Tensor:
        s_a, b_a, s_f, b_f = self.mod(cond).chunk(4, dim=-1)   # each [B, D]
        # Broadcast to sequence dim
        s_a = s_a.unsqueeze(1); b_a = b_a.unsqueeze(1)
        s_f = s_f.unsqueeze(1); b_f = b_f.unsqueeze(1)

        # ── Self-attention block ─────────────────────────────────────────
        h = (1 + s_a) * self.norm1(x) + b_a
        h, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + h

        # ── Feed-forward block ───────────────────────────────────────────
        h = (1 + s_f) * self.norm2(x) + b_f
        x = x + self.ff(h)
        return x


# ---------------------------------------------------------------------------
# Full Denoiser
# ---------------------------------------------------------------------------

class ConditionalDenoiser(nn.Module):
    """
    Conditional latent denoiser.

    forward(x_t, t, amp_cond, mic_cond, amp_mask, mic_mask) → ε̂
    """

    def __init__(self, cfg: AMPLDMConfig):
        super().__init__()
        d = cfg.denoiser

        self.input_proj = nn.Linear(d.latent_dim, d.hidden_dim)

        # Learnable positional embedding (better than sinusoidal for latents)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, d.max_seq_len, d.hidden_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.cond_embedder = ConditionEmbedder(d)

        self.layers = nn.ModuleList([
            AdaLNTransformerLayer(
                hidden_dim = d.hidden_dim,
                num_heads  = d.num_heads,
                ff_mult    = d.ff_mult,
                dropout    = d.dropout,
            )
            for _ in range(d.num_layers)
        ])

        self.out_norm = nn.LayerNorm(d.hidden_dim)
        self.out_proj = nn.Linear(d.hidden_dim, d.latent_dim)

        # Initialise output projection to zero (stabilises early training)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    # ------------------------------------------------------------------
    def forward(
        self,
        x_t: torch.Tensor,               # [B, L, D_lat]
        t: torch.Tensor,                 # [B]  int
        amp_cond: torch.Tensor,          # [B]  float
        mic_cond: torch.Tensor,          # [B]  float (normalised)
        attn_mask: torch.Tensor,         # [B, L]  True = real token
        amp_mask: Optional[torch.Tensor] = None,   # [B] True = use AMP
        mic_mask: Optional[torch.Tensor] = None,   # [B] True = use MIC
    ) -> torch.Tensor:
        """
        Returns predicted noise ε̂  [B, L, D_lat].
        amp_mask / mic_mask = None means always condition (inference).
        """
        B, L, _ = x_t.shape
        if amp_mask is None:
            amp_mask = torch.ones(B, dtype=torch.bool, device=x_t.device)
        if mic_mask is None:
            mic_mask = torch.ones(B, dtype=torch.bool, device=x_t.device)

        cond = self.cond_embedder(t, amp_cond, mic_cond, amp_mask, mic_mask)

        h = self.input_proj(x_t) + self.pos_embed[:, :L]
        pad_mask = ~attn_mask                             # True = padding (ignored)

        for layer in self.layers:
            h = layer(h, cond, key_padding_mask=pad_mask)

        return self.out_proj(self.out_norm(h))

    # ------------------------------------------------------------------
    def forward_cfg(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        amp_cond: torch.Tensor,
        mic_cond: torch.Tensor,
        attn_mask: torch.Tensor,
        amp_cfg_scale: float = 3.0,
        mic_cfg_scale: float = 2.0,
    ) -> torch.Tensor:
        """
        Dual classifier-free guidance prediction.

        CFG decomposition (following the multi-condition CFG of DALL-E 2):
            ε_guided = ε_uncond
                     + amp_s * (ε_amp_only - ε_uncond)
                     + mic_s * (ε_mic_only - ε_uncond)
                     + amp_s * mic_s * (ε_full - ε_amp_only - ε_mic_only + ε_uncond)

        In practice, a simpler 2-forward-pass version:
            ε_guided ≈ ε_uncond
                     + amp_s * (ε_full - ε_uncond)   [AMP-guided direction]
                     + mic_s * (ε_full_mic - ε_uncond)  [MIC-guided direction]
        We use the 4-pass decomposition for correctness.
        """
        B = x_t.shape[0]
        ones  = torch.ones(B, dtype=torch.bool, device=x_t.device)
        zeros = torch.zeros(B, dtype=torch.bool, device=x_t.device)

        # 4 forward passes for dual CFG
        eps_full     = self.forward(x_t, t, amp_cond, mic_cond, attn_mask, ones,  ones)
        eps_amp_only = self.forward(x_t, t, amp_cond, mic_cond, attn_mask, ones,  zeros)
        eps_mic_only = self.forward(x_t, t, amp_cond, mic_cond, attn_mask, zeros, ones)
        eps_uncond   = self.forward(x_t, t, amp_cond, mic_cond, attn_mask, zeros, zeros)

        w_a = amp_cfg_scale
        w_m = mic_cfg_scale

        # Composition of the two conditional directions.
        #
        #   "product"  (default, unchanged): the 4-pass decomposition above.
        #       Collecting terms, the coefficient on the AMP-conditional
        #       direction is w_a * (1 - w_m). It is therefore 0 at w_m = 1 and
        #       negative for w_m > 1, so the AMP condition is cancelled or
        #       inverted whenever MIC guidance is active.
        #
        #   "additive": each conditional direction is applied with its own
        #       strength and the cross term is dropped, so the coefficient on
        #       the AMP direction is w_a for any w_m.
        #
        # Select with the environment variable AMP_LDM_CFG_COMPOSE.
        compose = os.environ.get("AMP_LDM_CFG_COMPOSE", "product").lower()

        if compose == "additive":
            eps_guided = (
                eps_uncond
                + w_a * (eps_amp_only - eps_uncond)
                + w_m * (eps_mic_only - eps_uncond)
            )
        else:
            eps_guided = (
                eps_uncond
                + w_a * (eps_amp_only - eps_uncond)
                + w_m * (eps_mic_only - eps_uncond)
                + w_a * w_m * (eps_full - eps_amp_only - eps_mic_only + eps_uncond)
            )
        return eps_guided
