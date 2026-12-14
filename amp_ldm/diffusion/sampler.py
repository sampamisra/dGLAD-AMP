"""
amp_ldm/diffusion/sampler.py
=============================
Reverse-diffusion samplers:
  • DDPMSampler   – ancestral sampling (stochastic)
  • DDIMSampler   – deterministic / semi-deterministic sampling

Both support DUAL GUIDANCE at each denoising step:
    1. Classifier-Free Guidance   (denoiser's own conditional/unconditional scores)
    2. Classifier / Predictor Guidance  (gradient of the frozen dual predictor heads)

Generation modes:
    • de_novo    – start from pure Gaussian noise z_T ~ N(0,I)
    • analog     – start from a seed latent, add noise up to timestep t_start,
                   then denoise from there (controlled inpainting in latent space)
"""

from __future__ import annotations
import logging
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from amp_ldm.diffusion.schedule import NoiseSchedule

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Type alias for the denoiser callable
# ---------------------------------------------------------------------------

DenoiserFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]
# signature: (x_t, t, amp_cond, mic_cond, attn_mask) → ε̂


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract(a: torch.Tensor, t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    vals = a[t].float()
    while vals.ndim < ref.ndim:
        vals = vals.unsqueeze(-1)
    return vals.expand_as(ref)


# ---------------------------------------------------------------------------
# DDPM Sampler
# ---------------------------------------------------------------------------

class DDPMSampler:
    """
    Standard DDPM ancestral sampler with dual guidance.
    """

    def __init__(self, schedule: NoiseSchedule):
        self.sch = schedule

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        denoiser_fn: DenoiserFn,
        amp_cond: torch.Tensor,          # [B]
        mic_cond: torch.Tensor,          # [B]
        attn_mask: torch.Tensor,         # [B, L]
        amp_cfg_scale: float = 3.0,
        mic_cfg_scale: float = 2.0,
        amp_grad_scale: float = 0.0,
        mic_grad_scale: float = 0.0,
        predictor=None,                  # DualPredictor instance
        target_amp: float = 1.0,
        target_mic: float = 0.0,
        device: torch.device = torch.device("cpu"),
        seed_latent: Optional[torch.Tensor] = None,
        t_start: Optional[int] = None,   # for analog mode
        init_std: float = 1.0,           # std of the de-novo start distribution
        verbose: bool = False,
    ) -> torch.Tensor:
        """
        Returns denoised latent z_0  [B, L, D_lat].

        Parameters
        ----------
        seed_latent : [B, L, D_lat]  – for analog mode; must set t_start too
        t_start     : int            – noise level to start from (analog mode)
        """
        T = self.sch.T

        if seed_latent is not None and t_start is not None:
            # Analog mode: noise seed to t_start and denoise from there
            assert 0 < t_start <= T
            t_tensor = torch.full((shape[0],), t_start - 1, dtype=torch.long, device=device)
            x = self.sch.q_sample(seed_latent.to(device), t_tensor)
            timesteps = list(range(t_start - 1, -1, -1))
        else:
            # De-novo mode: start from pure Gaussian noise
            x = torch.randn(shape, device=device) * init_std
            timesteps = list(range(T - 1, -1, -1))

        amp_cond = amp_cond.to(device)
        mic_cond = mic_cond.to(device)
        attn_mask = attn_mask.to(device)

        for i, t_val in enumerate(timesteps):
            if verbose and i % 100 == 0:
                log.debug(f"DDPM step {i}/{len(timesteps)}")

            t = torch.full((shape[0],), t_val, dtype=torch.long, device=device)

            # ── 1. Dual CFG prediction ──────────────────────────────────
            eps_pred = denoiser_fn(x, t, amp_cond, mic_cond, attn_mask,
                                   amp_cfg_scale, mic_cfg_scale)

            # ── 2. Reconstruct x_0 from eps_pred ────────────────────────
            sqrt_ab    = _extract(self.sch.sqrt_alphas_bar, t, x)
            sqrt_1mab  = _extract(self.sch.sqrt_one_minus_alphas_bar, t, x)
            x0_pred    = (x - sqrt_1mab * eps_pred) / (sqrt_ab + 1e-8)
            x0_pred    = x0_pred.clamp(-4.0, 4.0)

            # ── 3. Predictor gradient guidance ──────────────────────────
            if predictor is not None and (amp_grad_scale > 0 or mic_grad_scale > 0):
                if amp_grad_scale > 0:
                    g_amp = predictor.amp_gradient(x0_pred, attn_mask, target_amp)
                    eps_pred = eps_pred - amp_grad_scale * sqrt_1mab * g_amp
                if mic_grad_scale > 0:
                    g_mic = predictor.mic_gradient(x0_pred, attn_mask, target_mic)
                    eps_pred = eps_pred - mic_grad_scale * sqrt_1mab * g_mic

            # ── 4. DDPM reverse step ─────────────────────────────────────
            mean, log_var = self.sch.q_posterior(x0_pred, x, t)
            if t_val > 0:
                noise = torch.randn_like(x)
                x = mean + (0.5 * log_var).exp() * noise
            else:
                x = mean

        return x


# ---------------------------------------------------------------------------
# DDIM Sampler
# ---------------------------------------------------------------------------

class DDIMSampler:
    """
    Deterministic DDIM sampler with dual guidance.
    Requires far fewer steps than DDPM (typically 50 vs 1000).
    """

    def __init__(self, schedule: NoiseSchedule, ddim_steps: int = 50, eta: float = 0.0):
        self.sch = schedule
        self.eta = eta
        # Build sub-sampled timestep sequence
        stride = max(1, schedule.T // ddim_steps)
        self.timesteps = list(range(schedule.T - 1, -1, -stride))

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        denoiser_fn: DenoiserFn,
        amp_cond: torch.Tensor,
        mic_cond: torch.Tensor,
        attn_mask: torch.Tensor,
        amp_cfg_scale: float = 3.0,
        mic_cfg_scale: float = 2.0,
        amp_grad_scale: float = 0.0,
        mic_grad_scale: float = 0.0,
        predictor=None,
        target_amp: float = 1.0,
        target_mic: float = 0.0,
        device: torch.device = torch.device("cpu"),
        seed_latent: Optional[torch.Tensor] = None,
        t_start: Optional[int] = None,
        init_std: float = 1.0,
        verbose: bool = False,
    ) -> torch.Tensor:
        T = self.sch.T

        if seed_latent is not None and t_start is not None:
            t_tensor = torch.full((shape[0],), t_start - 1, dtype=torch.long, device=device)
            x = self.sch.q_sample(seed_latent.to(device), t_tensor)
            # Filter timestep sequence to those ≤ t_start
            timesteps_use = [ts for ts in self.timesteps if ts < t_start]
        else:
            x = torch.randn(shape, device=device) * init_std
            timesteps_use = self.timesteps

        amp_cond  = amp_cond.to(device)
        mic_cond  = mic_cond.to(device)
        attn_mask = attn_mask.to(device)

        for i, t_val in enumerate(timesteps_use):
            if verbose and i % 10 == 0:
                log.debug(f"DDIM step {i}/{len(timesteps_use)}")

            t = torch.full((shape[0],), t_val, dtype=torch.long, device=device)

            # ── 1. Dual CFG prediction ──────────────────────────────────
            eps_pred = denoiser_fn(x, t, amp_cond, mic_cond, attn_mask,
                                   amp_cfg_scale, mic_cfg_scale)

            # ── 2. Reconstruct x_0 ──────────────────────────────────────
            sqrt_ab   = _extract(self.sch.sqrt_alphas_bar, t, x)
            sqrt_1mab = _extract(self.sch.sqrt_one_minus_alphas_bar, t, x)
            x0_pred   = (x - sqrt_1mab * eps_pred) / (sqrt_ab + 1e-8)
            x0_pred   = x0_pred.clamp(-4.0, 4.0)

            # ── 3. Predictor gradient guidance ──────────────────────────
            if predictor is not None and (amp_grad_scale > 0 or mic_grad_scale > 0):
                if amp_grad_scale > 0:
                    g_amp = predictor.amp_gradient(x0_pred, attn_mask, target_amp)
                    x0_pred = x0_pred + amp_grad_scale * g_amp
                if mic_grad_scale > 0:
                    g_mic = predictor.mic_gradient(x0_pred, attn_mask, target_mic)
                    x0_pred = x0_pred + mic_grad_scale * g_mic

            # ── 4. DDIM step ─────────────────────────────────────────────
            t_prev = t_val - max(1, self.sch.T // len(self.timesteps))
            if t_prev < 0:
                x = x0_pred
            else:
                t_prev_tensor = torch.full_like(t, max(0, t_prev))
                ab_prev = _extract(self.sch.alphas_bar, t_prev_tensor, x)
                ab_curr = _extract(self.sch.alphas_bar, t, x)
                sigma = (
                    self.eta
                    * ((1 - ab_prev) / (1 - ab_curr) * (1 - ab_curr / ab_prev)).sqrt()
                )
                dir_x0 = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps_pred
                x = ab_prev.sqrt() * x0_pred + dir_x0
                if self.eta > 0:
                    x = x + sigma * torch.randn_like(x)

        return x
