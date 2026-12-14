"""
amp_ldm/models/amp_ldm.py
==========================
Master model class: AMP-LDM
Combines ESM encoder, Latent AE, Conditional Denoiser, and Dual Predictor.

                          ┌─────────────────────────────────────┐
                          │              AMP-LDM                 │
  Sequence                │                                       │
  ────────►  ESM Encoder  │  → ESM hidden  → Latent AE Encoder   │
                          │                      ↓ z             │
   AMP cond ──────────────┼──────────────► Denoiser (AdaLN)      │
   MIC cond ──────────────┼──────────────►   ↓ ε̂                │
                          │              Loss + KL + Predictors  │
                          └─────────────────────────────────────┘

Training phases:
  Phase 1: Train ESM encoder + Latent AE (reconstruction + KL)
  Phase 2: Freeze AE; train Denoiser + Predictors
  Phase 3 (opt): Joint fine-tune with low LR
"""

from __future__ import annotations
import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from amp_ldm.config import AMPLDMConfig
from amp_ldm.models.esm_encoder import ESMEncoder
from amp_ldm.models.latent_ae import PeptideLatentAE
from amp_ldm.models.denoiser import ConditionalDenoiser
from amp_ldm.models.predictor import DualPredictor
from amp_ldm.models.external_guidance import load_external_predictor
from amp_ldm.diffusion.schedule import NoiseSchedule
from amp_ldm.diffusion.sampler import DDIMSampler, DDPMSampler

log = logging.getLogger(__name__)


class AMPLDM(nn.Module):
    """
    Full AMP-LDM model.

    Parameters
    ----------
    cfg : AMPLDMConfig
    """

    def __init__(self, cfg: AMPLDMConfig):
        super().__init__()
        self.cfg = cfg

        # ── Sub-models ───────────────────────────────────────────────────
        self.esm_encoder = ESMEncoder(
            model_name             = cfg.esm.model_name,
            freeze_encoder         = cfg.esm.freeze_encoder,
            finetune_last_n_layers = cfg.esm.finetune_last_n_layers,
        )
        self.latent_ae   = PeptideLatentAE(cfg)
        self.denoiser    = ConditionalDenoiser(cfg)
        self.predictor   = DualPredictor(cfg)

        # ── Noise schedule ───────────────────────────────────────────────
        self.schedule = NoiseSchedule(
            T        = cfg.diffusion.T,
            schedule = cfg.diffusion.beta_schedule,
            beta_start = cfg.diffusion.beta_start,
            beta_end   = cfg.diffusion.beta_end,
        )

        # ── Samplers ─────────────────────────────────────────────────────
        self.ddim_sampler = DDIMSampler(
            self.schedule,
            ddim_steps = cfg.diffusion.ddim_steps,
            eta        = cfg.diffusion.ddim_eta,
        )
        self.ddpm_sampler = DDPMSampler(self.schedule)

        self.external_predictor = None   # set via load_external_guidance()

        log.info(
            f"AMP-LDM initialised | "
            f"ESM={cfg.esm.model_name} | "
            f"latent_dim={cfg.ae.latent_dim} | "
            f"denoiser_layers={cfg.denoiser.num_layers}"
        )

    # ==================================================================
    # Phase 1 – Latent AE training step
    # ==================================================================

    def ae_step(
        self,
        batch: Dict[str, torch.Tensor],
        step: int,
    ) -> Dict:
        """
        Forward pass for Phase-1 AE training.
        Includes AMP/MIC auxiliary losses on the posterior mean to encourage
        semantically structured latent space.
        """
        device    = next(self.parameters()).device
        token_ids = batch["token_ids"].to(device)      # [B, L]
        attn_mask = batch["attn_mask"].to(device)      # [B, L]

        sequences = batch.get("sequence")              # list of str

        # 1. ESM encoding
        if sequences is not None:
            esm_hidden, esm_mask = self.esm_encoder.embed_sequences(
                sequences, max_length=self.cfg.ae.max_seq_len + 2
            )
        else:
            raise ValueError("ae_step requires 'sequence' strings in batch")

        # Align ESM mask with token_ids mask (ESM may differ slightly due to BOS/EOS)
        L = attn_mask.shape[1]
        esm_hidden = esm_hidden[:, :L, :]

        # 2. VAE forward
        out = self.latent_ae(esm_hidden, attn_mask, token_ids, step=step)

        # 3. Auxiliary predictor losses on the clean (noise-free) latent
        pred_losses = self.predictor.compute_loss(
            z           = out["mu"],              # use mean for stability
            attn_mask   = attn_mask,
            amp_labels  = batch["amp_label"].to(device),
            amp_known   = batch["amp_known"].to(device),
            mic_targets = batch["mic_value"].to(device),
            mic_known   = batch["mic_known"].to(device),
        )

        total = out["loss"] + 0.5 * pred_losses["loss"]  # was 0.1

        return {
            "loss": total,
            "ae_recon": out["loss_dict"]["recon"],
            "ae_kl":    out["loss_dict"]["kl"],
            "pred_amp": pred_losses["amp_loss"],
            "pred_mic": pred_losses["mic_loss"],
        }

    # ==================================================================
    # Phase 2 – Diffusion training step
    # ==================================================================

    def diffusion_step(
        self,
        batch: Dict[str, torch.Tensor],
        step: int,
    ) -> Dict:
        """
        Forward pass for Phase-2 diffusion training.
        Assumes latents are PRE-COMPUTED (via encode_dataset script).
        """
        device    = next(self.parameters()).device
        z0        = batch["z"].to(device)              # [B, L, D_lat]
        attn_mask = batch["attn_mask"].to(device)      # [B, L]
        amp_label = batch["amp_label"].to(device)      # [B]
        amp_known = batch["amp_known"].to(device)      # [B]
        mic_value = batch["mic_value"].to(device)      # [B]
        mic_known = batch["mic_known"].to(device)      # [B]
        B = z0.shape[0]

        # ── Classifier-free guidance masking ─────────────────────────────
        g  = self.cfg.guidance
        amp_mask = amp_known & (torch.rand(B, device=device) > g.amp_drop_prob)
        mic_mask = mic_known & (torch.rand(B, device=device) > g.mic_drop_prob)
        # Joint drop
        joint_drop = torch.rand(B, device=device) < g.joint_drop_prob
        amp_mask = amp_mask & ~joint_drop
        mic_mask = mic_mask & ~joint_drop

        # ── Sample timesteps ─────────────────────────────────────────────
        t = torch.randint(0, self.cfg.diffusion.T, (B,), device=device)

        # ── Forward noising ──────────────────────────────────────────────
        noise = torch.randn_like(z0)
        z_t   = self.schedule.q_sample(z0, t, noise)

        # ── Predict noise ────────────────────────────────────────────────
        eps_pred = self.denoiser(
            x_t       = z_t,
            t         = t,
            amp_cond  = amp_label,
            mic_cond  = mic_value,
            attn_mask = attn_mask,
            amp_mask  = amp_mask,
            mic_mask  = mic_mask,
        )

        # ── Denoising loss (MSE on noise, weighted by mask) ───────────────
        mask_f = attn_mask.unsqueeze(-1).float()
        diff_loss = (
            F.mse_loss(eps_pred * mask_f, noise * mask_f, reduction="sum")
            / (mask_f.sum() + 1e-8)
        )

        # ── Predictor losses on denoised (x_0 prediction) ────────────────
        sqrt_ab   = self.schedule._extract(self.schedule.sqrt_alphas_bar, t, z_t)
        sqrt_1mab = self.schedule._extract(self.schedule.sqrt_one_minus_alphas_bar, t, z_t)
        z0_pred   = (z_t - sqrt_1mab * eps_pred) / (sqrt_ab + 1e-8)
        z0_pred   = z0_pred.clamp(-4.0, 4.0)

        pred_losses = self.predictor.compute_loss(
            z           = z0_pred,
            attn_mask   = attn_mask,
            amp_labels  = amp_label,
            amp_known   = amp_known,
            mic_targets = mic_value,
            mic_known   = mic_known,
        )

        total = diff_loss + 0.5 * pred_losses["loss"]

        return {
            "loss":       total,
            "diff_loss":  diff_loss.item(),
            "pred_amp":   pred_losses["amp_loss"],
            "pred_mic":   pred_losses["mic_loss"],
        }

    # ==================================================================
    # Generation API
    # ==================================================================

    @torch.no_grad()
    def generate(
        self,
        n_samples: int,
        target_amp: float = 1.0,
        target_mic_norm: float = 0.0,
        min_length: int = 5,
        max_length: int = 25,
        sampler: str = "ddim",
        amp_cfg_scale: Optional[float] = None,
        mic_cfg_scale: Optional[float] = None,
        amp_grad_scale: Optional[float] = None,
        mic_grad_scale: Optional[float] = None,
        seed_sequences: Optional[List[str]] = None,
        noise_fraction: float = 0.5,
        init_std: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> List[str]:
        """
        Generate peptide sequences.

        Parameters
        ----------
        n_samples        : number of sequences to generate
        target_amp       : 1.0 = generate AMPs, 0.0 = non-AMPs
        target_mic_norm  : normalised MIC target [0,1]; lower = more potent
        min_length       : minimum peptide length (default 5)
        max_length       : maximum peptide length (default 25)
        sampler          : "ddim" (fast) or "ddpm" (stochastic)
        amp_cfg_scale    : CFG scale for AMP condition
        mic_cfg_scale    : CFG scale for MIC condition
        amp_grad_scale   : predictor gradient guidance for AMP
        mic_grad_scale   : predictor gradient guidance for MIC
        seed_sequences   : if provided → analog refinement mode
        noise_fraction   : fraction of diffusion timesteps to noise in analog mode
        init_std         : std of the de-novo start distribution. Defaults to 1.0, which
                           assumes unit-variance latents. If the autoencoder's latents are
                           not unit-variance, de-novo sampling starts off-manifold and the
                           reverse process cannot recover; set this to the latent std as a
                           diagnostic. The real fix is to scale latents before training the
                           denoiser (see scripts/compute_latent_scale.py).
        device           : computation device (defaults to model's device)

        Returns
        -------
        List[str]  generated / refined amino acid sequences
        """
        if device is None:
            device = next(self.parameters()).device

        g   = self.cfg.guidance
        cfg = self.cfg

        amp_s   = amp_cfg_scale  or g.amp_cfg_scale
        mic_s   = mic_cfg_scale  or g.mic_cfg_scale
        amp_gs  = amp_grad_scale or g.amp_grad_scale
        mic_gs  = mic_grad_scale or g.mic_grad_scale

        L    = cfg.ae.max_seq_len
        D    = cfg.ae.latent_dim
        shape = (n_samples, L, D)

        # Build condition tensors
        amp_cond  = torch.full((n_samples,), target_amp,      dtype=torch.float32, device=device)
        mic_cond  = torch.full((n_samples,), target_mic_norm, dtype=torch.float32, device=device)
        # Sample a random length per sequence in [min_length, max_length]
        max_length = min(max_length, L)
        lengths   = torch.randint(min_length, max_length + 1, (n_samples,))
        attn_mask = torch.zeros(n_samples, L, dtype=torch.bool, device=device)
        for i, l in enumerate(lengths):
            attn_mask[i, :l] = True

        # Analog mode: encode seed sequences
        seed_latent = None
        t_start     = None
        if seed_sequences is not None:
            assert len(seed_sequences) == n_samples
            esm_h, esm_m = self.esm_encoder.embed_sequences(
                seed_sequences, max_length=L + 2
            )
            esm_h = esm_h[:, :L, :]
            z_seed, _, _ = self.latent_ae.encode(esm_h, attn_mask)
            # Seeds enter the diffusion in its unit-variance space, same as training
            seed_latent = z_seed * cfg.diffusion.latent_scale
            t_start = max(1, int(cfg.diffusion.T * noise_fraction))
            log.info(f"Analog mode: noising seed to t={t_start}/{cfg.diffusion.T}")

        # Wrap denoiser with CFG
        def denoiser_fn(x_t, t, amp_c, mic_c, mask, amp_s_, mic_s_):
            return self.denoiser.forward_cfg(
                x_t, t, amp_c, mic_c, mask,
                amp_cfg_scale=amp_s_, mic_cfg_scale=mic_s_,
            )

        # Use external pretrained classifiers for gradient guidance if loaded
        active_predictor = self.external_predictor if self.external_predictor is not None \
                           else self.predictor

        # Sampling
        if sampler == "ddim":
            z0 = self.ddim_sampler.sample(
                shape         = shape,
                denoiser_fn   = denoiser_fn,
                amp_cond      = amp_cond,
                mic_cond      = mic_cond,
                attn_mask     = attn_mask,
                amp_cfg_scale = amp_s,
                mic_cfg_scale = mic_s,
                amp_grad_scale= amp_gs,
                mic_grad_scale= mic_gs,
                predictor     = active_predictor,
                target_amp    = target_amp,
                target_mic    = target_mic_norm,
                device        = device,
                seed_latent   = seed_latent,
                t_start       = t_start,
                init_std      = init_std,
            )
        else:
            z0 = self.ddpm_sampler.sample(
                shape         = shape,
                denoiser_fn   = denoiser_fn,
                amp_cond      = amp_cond,
                mic_cond      = mic_cond,
                attn_mask     = attn_mask,
                amp_cfg_scale = amp_s,
                mic_cfg_scale = mic_s,
                amp_grad_scale= amp_gs,
                mic_grad_scale= mic_gs,
                predictor     = active_predictor,
                target_amp    = target_amp,
                target_mic    = target_mic_norm,
                device        = device,
                seed_latent   = seed_latent,
                t_start       = t_start,
                init_std      = init_std,
            )

        # Back out of the diffusion's unit-variance space into the AE's latent space
        z0 = z0 / cfg.diffusion.latent_scale

        # Decode latent → sequences
        sequences = self.latent_ae.reconstruct_sequences(z0, attn_mask)
        return sequences

    # ==================================================================
    # Encode a dataset of sequences to latents  (for Phase-2 caching)
    # ==================================================================

    @torch.no_grad()
    def encode_to_latents(
        self,
        sequences: List[str],
        attn_masks: torch.Tensor,
        batch_size: int = 64,
    ) -> torch.Tensor:
        """
        Encode a list of sequences to latent means (no sampling noise).
        Returns mu tensor [N, L, D_lat].
        """
        device = next(self.parameters()).device
        L = self.cfg.ae.max_seq_len
        all_mu = []

        for i in range(0, len(sequences), batch_size):
            batch_seqs  = sequences[i:i + batch_size]
            batch_masks = attn_masks[i:i + batch_size].to(device)

            esm_h, _ = self.esm_encoder.embed_sequences(batch_seqs, max_length=L + 2)
            esm_h    = esm_h[:, :L, :]
            mu, _    = self.latent_ae.encoder(esm_h, batch_masks)
            all_mu.append(mu.cpu())

        return torch.cat(all_mu, dim=0)

    # ==================================================================
    # External pretrained guidance
    # ==================================================================

    def load_external_guidance(
        self,
        amp_ckpt: str,
        mic_ckpt: str,
        device: Optional[torch.device] = None,
    ):
        """
        Load standalone pretrained AMP / MIC models for gradient guidance.
        Once called, generation uses these models instead of the built-in
        DualPredictor heads.

        Parameters
        ----------
        amp_ckpt : path to NoConvAmpClassifier state-dict
                   (model_B_fixed_same_eval/amp_classifier_modelB_final.pt)
        mic_ckpt : path to VeltriNet state-dict
                   (model_mic_regression/mic_regressor_best.pt)
        """
        if device is None:
            device = next(self.parameters()).device
        self.external_predictor = load_external_predictor(
            decoder   = self.latent_ae.decode,
            amp_ckpt  = amp_ckpt,
            mic_ckpt  = mic_ckpt,
            device    = device,
        )
        log.info("External gradient guidance loaded.")

    # ==================================================================
    # I/O
    # ==================================================================

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.state_dict(),
            "cfg":         self.cfg,
        }, path)
        log.info(f"Saved model to {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "AMPLDM":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(ckpt["cfg"])
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        log.info(f"Loaded model from {path}")
        return model
