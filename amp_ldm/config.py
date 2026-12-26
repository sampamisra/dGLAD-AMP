"""
AMP-LDM Configuration
=====================
All hyper-parameters in one place; override in your launch scripts.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Amino-acid vocabulary (standard 20 AA + special tokens)
# ---------------------------------------------------------------------------
AA_CHARS = list("ACDEFGHIKLMNPQRSTVWY")          # 20 canonical amino acids
SPECIAL_TOKENS = ["<pad>", "<mask>", "<unk>"]     # 3 special tokens → vocab 23

AA_TO_IDX = {aa: i + len(SPECIAL_TOKENS) for i, aa in enumerate(AA_CHARS)}
AA_TO_IDX.update({"<pad>": 0, "<mask>": 1, "<unk>": 2})
IDX_TO_AA = {v: k for k, v in AA_TO_IDX.items()}
VOCAB_SIZE = len(AA_CHARS) + len(SPECIAL_TOKENS)  # 23

PAD_IDX   = AA_TO_IDX["<pad>"]
MASK_IDX  = AA_TO_IDX["<mask>"]


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ESMConfig:
    """Protein language model backbone."""
    model_name: str = "facebook/esm2_t6_8M_UR50D"
    # Dimensions: 8M→320, 35M→480, 150M→640, 650M→1280
    esm_dim: int = 320
    freeze_encoder: bool = True          # set False to fine-tune ESM
    # If True, we still allow fine-tuning of last N transformer layers
    finetune_last_n_layers: int = 2       # only used when freeze_encoder=True


@dataclass
class LatentAEConfig:
    """
    Peptide Latent Autoencoder.

    Architecture:
        Encoder : ESM [B,L,D_esm]
                  → lightweight transformer encoder
                  → μ, log-σ²  [B,L,D_lat]
                  → reparameterize → z [B,L,D_lat]
        Decoder : z [B,L,D_lat]
                  → lightweight transformer decoder
                  → logits [B,L,vocab_size]
    """
    esm_dim: int = 320
    latent_dim: int = 64              # per-position latent dimension
    encoder_hidden: int = 256
    encoder_layers: int = 3
    encoder_heads: int = 8
    decoder_hidden: int = 256
    decoder_layers: int = 3
    decoder_heads: int = 8
    max_seq_len: int = 25             # pad/truncate to this length (paper: ≤25 AA)
    dropout: float = 0.1
    kl_weight: float = 1e-4           # β for β-VAE
    kl_anneal_steps: int = 5000       # linear ramp from 0 → kl_weight


@dataclass
class DenoiserConfig:
    """
    Conditional Transformer Denoiser.

    Operates in latent space: x_t [B, L, D_lat]
    Conditions injected via AdaLayerNorm at every layer:
        - timestep embedding   → scale/shift
        - AMP embedding        → scale/shift
        - MIC embedding        → scale/shift
    """
    latent_dim: int = 64
    hidden_dim: int = 512
    num_layers: int = 8
    num_heads: int = 8
    ff_mult: int = 4                  # feed-forward hidden = hidden_dim * ff_mult
    dropout: float = 0.1
    max_seq_len: int = 25

    # Condition embedding dims
    time_embed_dim: int = 256
    amp_embed_dim: int = 128
    mic_embed_dim: int = 128

    # MIC normalisation (log10 scale from data: -1.64 to 3.51)
    mic_min: float = -2.0
    mic_max: float = 4.0


@dataclass
class PredictorConfig:
    """
    Dual predictor heads operating on denoised latents.
    Both are attached to the denoiser output for classifier guidance.
    """
    latent_dim: int = 64
    max_seq_len: int = 25

    # AMP head (binary classification)
    amp_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])

    # MIC head (scalar regression, log10 MIC in μM)
    mic_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.1


@dataclass
class DiffusionConfig:
    """Noise schedule and DDPM/DDIM parameters."""
    T: int = 1000                     # total diffusion steps
    beta_schedule: str = "cosine"     # "linear" | "cosine" | "sqrt"
    beta_start: float = 1e-4          # only for linear schedule
    beta_end: float = 0.02            # only for linear schedule
    # DDIM sampling steps (use fewer for fast inference)
    ddim_steps: int = 50
    ddim_eta: float = 0.0             # 0.0 → deterministic DDIM

    # Latents are multiplied by this before diffusion and divided by it after sampling,
    # so the denoiser works in unit-variance space (cf. Stable Diffusion's 0.18215).
    # The AE's raw latents here have std ~0.287, so a denoiser trained at scale 1.0 sees a
    # signal far smaller than the unit noise it must separate, and de-novo sampling — which
    # starts from N(0,1) — begins off-manifold and never recovers.
    # 1.0 reproduces that original (broken) behaviour; set from scripts/compute_latent_scale.py.
    latent_scale: float = 1.0


@dataclass
class GuidanceConfig:
    """Dual guidance hyperparameters."""
    # Classifier-free guidance (CFG) scales
    amp_cfg_scale: float = 3.0        # > 1 = push toward target AMP class
    mic_cfg_scale: float = 2.0        # > 1 = push toward target MIC value

    # Classifier / predictor gradient guidance scales
    amp_grad_scale: float = 0.5       # gradient of AMP predictor head
    mic_grad_scale: float = 0.3       # gradient of MIC predictor head

    # Probability of dropping each condition during training (CFG training)
    amp_drop_prob: float = 0.15
    mic_drop_prob: float = 0.15
    joint_drop_prob: float = 0.05     # drop both simultaneously


@dataclass
class TrainingConfig:
    # ── Data paths ────────────────────────────────────────────────────────
    mic_data_path: str = "data/mic_data.csv"
    amp_pos_path: str = "data/unlabelled_positive.csv"
    amp_neg_path: str = "data/unlabelled_negative.csv"
    uniprot_train_path: str = "data/Uniprot_0_25_train.csv"
    uniprot_val_path: str = "data/Uniprot_0_25_val.csv"

    # ── Phase 1: Latent Autoencoder ───────────────────────────────────────
    ae_batch_size: int = 64
    ae_epochs: int = 60
    ae_lr: float = 3e-4
    ae_weight_decay: float = 1e-5
    ae_warmup_steps: int = 500
    ae_grad_clip: float = 1.0

    # ── Phase 2: Diffusion (LDM) ──────────────────────────────────────────
    diff_batch_size: int = 32
    diff_epochs: int = 200
    diff_lr: float = 1e-4
    diff_weight_decay: float = 1e-5
    diff_warmup_steps: int = 1000
    diff_grad_clip: float = 1.0

    # ── Phase 3 (optional): Joint fine-tune ──────────────────────────────
    joint_lr: float = 5e-5
    joint_epochs: int = 30

    # ── Misc ──────────────────────────────────────────────────────────────
    seed: int = 42
    num_workers: int = 4
    save_dir: str = "checkpoints"
    log_every: int = 100
    eval_every: int = 500
    device: str = "cuda"
    fp16: bool = True


@dataclass
class AMPLDMConfig:
    """Master config – compose all sub-configs."""
    esm: ESMConfig = field(default_factory=ESMConfig)
    ae: LatentAEConfig = field(default_factory=LatentAEConfig)
    denoiser: DenoiserConfig = field(default_factory=DenoiserConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        """Propagate shared dims to keep everything consistent."""
        lat = self.ae.latent_dim
        maxl = self.ae.max_seq_len

        self.denoiser.latent_dim = lat
        self.denoiser.max_seq_len = maxl
        self.predictor.latent_dim = lat
        self.predictor.max_seq_len = maxl

        self.ae.esm_dim = self.esm.esm_dim
