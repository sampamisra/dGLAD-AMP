"""
amp_ldm/diffusion/schedule.py
==============================
Noise schedules and the forward (noising) process for the latent diffusion model.

Supported schedules: linear, cosine, sqrt
All tensors are registered as buffers for device consistency.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Schedule functions
# ---------------------------------------------------------------------------

def linear_beta_schedule(T: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, T)


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Improved DDPM (Nichol & Dhariwal, 2021)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(0.0, 0.999).float()


def sqrt_beta_schedule(T: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """Sqrt schedule, empirically good for discrete latents."""
    return torch.sqrt(torch.linspace(beta_start, beta_end ** 2, T))


# ---------------------------------------------------------------------------
# NoiseSchedule module
# ---------------------------------------------------------------------------

class NoiseSchedule(nn.Module):
    """
    Pre-computes and caches all quantities needed for forward noising
    and DDPM/DDIM reverse sampling.
    """

    def __init__(
        self,
        T: int = 1000,
        schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.T = T

        if schedule == "linear":
            betas = linear_beta_schedule(T, beta_start, beta_end)
        elif schedule == "cosine":
            betas = cosine_beta_schedule(T)
        elif schedule == "sqrt":
            betas = sqrt_beta_schedule(T, beta_start, beta_end)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        alphas      = 1.0 - betas
        alphas_bar  = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = torch.cat([torch.ones(1), alphas_bar[:-1]])

        # Register all as buffers so they move with .to(device)
        self.register_buffer("betas",            betas)
        self.register_buffer("alphas",           alphas)
        self.register_buffer("alphas_bar",       alphas_bar)
        self.register_buffer("alphas_bar_prev",  alphas_bar_prev)
        self.register_buffer("sqrt_alphas_bar",       alphas_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_bar", (1 - alphas_bar).sqrt())
        self.register_buffer("sqrt_recip_alphas",         alphas.rsqrt())
        # Posterior variance q(x_{t-1} | x_t, x_0)
        self.register_buffer(
            "posterior_variance",
            betas * (1 - alphas_bar_prev) / (1 - alphas_bar + 1e-10),
        )
        self.register_buffer("log_posterior_variance",
            torch.log(self.posterior_variance.clamp(min=1e-20)))

    # ------------------------------------------------------------------
    def q_sample(
        self,
        x0: torch.Tensor,        # [B, ...]  clean latent
        t: torch.Tensor,         # [B]       int timesteps 0..T-1
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward noising: sample x_t ~ q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab   = self._extract(self.sqrt_alphas_bar, t, x0)
        sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_bar, t, x0)
        return sqrt_ab * x0 + sqrt_1mab * noise

    def q_posterior(
        self,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and log-var of q(x_{t-1} | x_t, x_0)."""
        coef1 = self._extract(
            self.betas * self.alphas_bar_prev.sqrt() / (1 - self.alphas_bar + 1e-10), t, xt
        )
        coef2 = self._extract(
            (1 - self.alphas_bar_prev) * self.alphas.sqrt() / (1 - self.alphas_bar + 1e-10), t, xt
        )
        mean    = coef1 * x0 + coef2 * xt
        log_var = self._extract(self.log_posterior_variance, t, xt)
        return mean, log_var

    # ------------------------------------------------------------------
    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Gather scalar coefficients for each sample and broadcast to ref shape."""
        vals = a[t].float()
        while vals.ndim < ref.ndim:
            vals = vals.unsqueeze(-1)
        return vals.expand_as(ref)
