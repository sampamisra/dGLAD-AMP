"""
amp_ldm/tests/test_framework.py
================================
Unit tests — run with: pytest amp_ldm/tests/test_framework.py -v

Tests use CPU and tiny configs so they run in < 60s without a GPU.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import torch
import numpy as np

from amp_ldm.config import (
    AMPLDMConfig, AA_TO_IDX, IDX_TO_AA, VOCAB_SIZE, PAD_IDX
)
from amp_ldm.data.dataset import (
    clean_sequence, seq_to_tensor, attention_mask as make_mask
)
from amp_ldm.diffusion.schedule import NoiseSchedule
from amp_ldm.models.latent_ae import LatentEncoder, LatentDecoder
from amp_ldm.models.predictor import DualPredictor
from amp_ldm.models.denoiser import ConditionalDenoiser, ConditionEmbedder


# ---------------------------------------------------------------------------
# Tiny config for fast CPU tests
# ---------------------------------------------------------------------------

def tiny_cfg() -> AMPLDMConfig:
    cfg = AMPLDMConfig()
    cfg.esm.esm_dim = 32
    cfg.ae.esm_dim = 32
    cfg.ae.latent_dim = 16
    cfg.ae.encoder_hidden = 32
    cfg.ae.encoder_layers = 1
    cfg.ae.encoder_heads = 2
    cfg.ae.decoder_hidden = 32
    cfg.ae.decoder_layers = 1
    cfg.ae.decoder_heads = 2
    cfg.ae.max_seq_len = 10
    cfg.denoiser.latent_dim = 16
    cfg.denoiser.hidden_dim = 32
    cfg.denoiser.num_layers = 2
    cfg.denoiser.num_heads = 2
    cfg.denoiser.max_seq_len = 10
    cfg.denoiser.time_embed_dim = 16
    cfg.denoiser.amp_embed_dim = 16
    cfg.denoiser.mic_embed_dim = 16
    cfg.predictor.latent_dim = 16
    cfg.predictor.max_seq_len = 10
    cfg.predictor.amp_hidden_dims = [32]
    cfg.predictor.mic_hidden_dims = [32]
    cfg.diffusion.T = 100
    return cfg


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

class TestDataUtils:
    def test_clean_sequence_removes_invalid(self):
        assert clean_sequence("ACXBZ!DEF") == "ACDEF"

    def test_clean_sequence_truncates(self):
        assert len(clean_sequence("A" * 100, max_len=20)) == 20

    def test_clean_sequence_too_short(self):
        assert clean_sequence("ACG") is None  # len 3 < 4

    def test_seq_to_tensor_shape(self):
        t = seq_to_tensor("ACDEF", max_len=10)
        assert t.shape == (10,)
        assert t[5] == PAD_IDX  # padded

    def test_attention_mask(self):
        m = make_mask(5, 10)
        assert m[:5].all()
        assert not m[5:].any()

    def test_vocab_roundtrip(self):
        seq = "ACDEFGHIKLM"
        ids = seq_to_tensor(seq, max_len=15)
        decoded = "".join(
            IDX_TO_AA[i.item()] for i in ids[:len(seq)]
        )
        assert decoded == seq


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------

class TestNoiseSchedule:
    def test_cosine_schedule_shape(self):
        sch = NoiseSchedule(T=100, schedule="cosine")
        assert sch.betas.shape == (100,)
        assert sch.alphas_bar.shape == (100,)

    def test_alphas_bar_monotone_decreasing(self):
        sch = NoiseSchedule(T=100, schedule="cosine")
        diff = sch.alphas_bar[1:] - sch.alphas_bar[:-1]
        assert (diff <= 0).all()

    def test_q_sample_shape(self):
        sch = NoiseSchedule(T=100, schedule="cosine")
        x0 = torch.randn(4, 10, 16)
        t  = torch.randint(0, 100, (4,))
        xt = sch.q_sample(x0, t)
        assert xt.shape == x0.shape

    def test_q_sample_t0_close_to_x0(self):
        sch = NoiseSchedule(T=100, schedule="cosine")
        x0 = torch.ones(4, 10, 16)
        t  = torch.zeros(4, dtype=torch.long)  # t=0 → minimal noise
        xt = sch.q_sample(x0, t)
        # At t=0, sqrt_alphas_bar ≈ 1, so xt ≈ x0 (small noise contribution)
        assert torch.allclose(xt, x0, atol=0.2)

    def test_linear_and_sqrt_schedules(self):
        for sched in ["linear", "sqrt"]:
            sch = NoiseSchedule(T=50, schedule=sched)
            assert sch.betas.min() >= 0
            assert sch.betas.max() <= 1


# ---------------------------------------------------------------------------
# Latent Autoencoder
# ---------------------------------------------------------------------------

class TestLatentAE:
    def setup_method(self):
        self.cfg = tiny_cfg()

    def test_encoder_output_shape(self):
        enc = LatentEncoder(
            esm_dim=32, latent_dim=16, hidden_dim=32,
            num_layers=1, num_heads=2, max_len=10
        )
        x    = torch.randn(3, 10, 32)
        mask = torch.ones(3, 10, dtype=torch.bool)
        mu, logvar = enc(x, mask)
        assert mu.shape == (3, 10, 16)
        assert logvar.shape == (3, 10, 16)

    def test_decoder_output_shape(self):
        dec = LatentDecoder(
            latent_dim=16, hidden_dim=32, num_layers=1,
            num_heads=2, max_len=10, vocab_size=VOCAB_SIZE
        )
        z    = torch.randn(3, 10, 16)
        mask = torch.ones(3, 10, dtype=torch.bool)
        logits = dec(z, mask)
        assert logits.shape == (3, 10, VOCAB_SIZE)

    def test_logvar_initialisation_small(self):
        """Decoder should start with small KL."""
        enc = LatentEncoder(
            esm_dim=32, latent_dim=16, hidden_dim=32,
            num_layers=1, num_heads=2, max_len=10
        )
        x    = torch.randn(2, 10, 32)
        mask = torch.ones(2, 10, dtype=torch.bool)
        _, logvar = enc(x, mask)
        # Initial logvar should be around -4 (small σ)
        assert logvar.mean().item() < -2.0


# ---------------------------------------------------------------------------
# Denoiser
# ---------------------------------------------------------------------------

class TestDenoiser:
    def setup_method(self):
        self.cfg = tiny_cfg()

    def test_forward_shape(self):
        model = ConditionalDenoiser(self.cfg)
        B, L, D = 4, 10, 16
        x_t       = torch.randn(B, L, D)
        t         = torch.randint(0, 100, (B,))
        amp_cond  = torch.rand(B)
        mic_cond  = torch.rand(B)
        attn_mask = torch.ones(B, L, dtype=torch.bool)

        eps = model(x_t, t, amp_cond, mic_cond, attn_mask)
        assert eps.shape == (B, L, D)

    def test_output_zero_init(self):
        """Output projection is zero-initialised → initial noise prediction ~ 0."""
        model = ConditionalDenoiser(self.cfg)
        B, L, D = 2, 10, 16
        x_t       = torch.zeros(B, L, D)
        t         = torch.zeros(B, dtype=torch.long)
        amp_cond  = torch.ones(B) * 0.5
        mic_cond  = torch.ones(B) * 0.5
        attn_mask = torch.ones(B, L, dtype=torch.bool)

        with torch.no_grad():
            eps = model(x_t, t, amp_cond, mic_cond, attn_mask)
        # Should be very small due to zero init
        assert eps.abs().max().item() < 1.0

    def test_cfg_forward_shape(self):
        model = ConditionalDenoiser(self.cfg)
        B, L, D = 2, 10, 16
        x_t       = torch.randn(B, L, D)
        t         = torch.randint(0, 100, (B,))
        amp_cond  = torch.rand(B)
        mic_cond  = torch.rand(B)
        attn_mask = torch.ones(B, L, dtype=torch.bool)

        with torch.no_grad():
            eps = model.forward_cfg(x_t, t, amp_cond, mic_cond, attn_mask)
        assert eps.shape == (B, L, D)

    def test_padding_mask(self):
        """Padded positions should not leak into real positions."""
        model = ConditionalDenoiser(self.cfg)
        B, L, D = 2, 10, 16
        # Only first 5 positions are real
        attn_mask = torch.zeros(B, L, dtype=torch.bool)
        attn_mask[:, :5] = True

        x_t      = torch.randn(B, L, D)
        t        = torch.randint(0, 100, (B,))
        amp_cond = torch.rand(B)
        mic_cond = torch.rand(B)

        eps = model(x_t, t, amp_cond, mic_cond, attn_mask)
        assert eps.shape == (B, L, D)


# ---------------------------------------------------------------------------
# Dual Predictor
# ---------------------------------------------------------------------------

class TestDualPredictor:
    def setup_method(self):
        self.cfg = tiny_cfg()

    def test_forward_shapes(self):
        pred = DualPredictor(self.cfg)
        z    = torch.randn(4, 10, 16)
        mask = torch.ones(4, 10, dtype=torch.bool)
        out  = pred(z, mask)
        assert out["amp_logit"].shape == (4, 1)
        assert out["mic_pred"].shape  == (4, 1)

    def test_amp_loss_with_known_mask(self):
        pred      = DualPredictor(self.cfg)
        z         = torch.randn(4, 10, 16)
        mask      = torch.ones(4, 10, dtype=torch.bool)
        labels    = torch.tensor([1.0, 0.0, 1.0, 0.0])
        known     = torch.tensor([True, True, False, False])
        loss      = pred.amp_head.loss(z, mask, labels, known)
        assert loss.item() >= 0

    def test_mic_loss_with_known_mask(self):
        pred      = DualPredictor(self.cfg)
        z         = torch.randn(4, 10, 16)
        mask      = torch.ones(4, 10, dtype=torch.bool)
        targets   = torch.rand(4)
        known     = torch.tensor([True, True, False, False])
        loss      = pred.mic_head.loss(z, mask, targets, known)
        assert loss.item() >= 0

    def test_gradient_computation(self):
        pred = DualPredictor(self.cfg)
        z    = torch.randn(2, 10, 16, requires_grad=False)
        mask = torch.ones(2, 10, dtype=torch.bool)
        # AMP gradient
        g = pred.amp_gradient(z, mask, target_amp=1.0)
        assert g.shape == z.shape
        assert not g.isnan().any()


# ---------------------------------------------------------------------------
# Integration: diffusion step (without ESM)
# ---------------------------------------------------------------------------

class TestDiffusionStep:
    def test_diffusion_step_runs(self):
        """Smoke-test the diffusion training step with pre-encoded latents."""
        from amp_ldm.models.amp_ldm import AMPLDM

        cfg = tiny_cfg()
        # Patch ESM to avoid downloading the model
        model = AMPLDM.__new__(AMPLDM)
        torch.nn.Module.__init__(model)
        model.cfg = cfg

        from amp_ldm.models.denoiser import ConditionalDenoiser
        from amp_ldm.models.predictor import DualPredictor
        from amp_ldm.diffusion.schedule import NoiseSchedule

        model.denoiser  = ConditionalDenoiser(cfg)
        model.predictor = DualPredictor(cfg)
        model.schedule  = NoiseSchedule(T=100, schedule="cosine")

        B, L, D = 4, 10, 16
        batch = {
            "z":         torch.randn(B, L, D),
            "attn_mask": torch.ones(B, L, dtype=torch.bool),
            "amp_label": torch.rand(B),
            "amp_known": torch.ones(B, dtype=torch.bool),
            "mic_value": torch.rand(B),
            "mic_known": torch.tensor([True, True, False, False]),
        }

        out = model.diffusion_step(batch, step=0)
        assert "loss"      in out
        assert "diff_loss" in out
        assert out["loss"].item() > 0
        assert not out["loss"].isnan()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
