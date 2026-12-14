# GLAD-AMP

Guided Latent Diffusion Model for Antimicrobial Peptide Generation

GLAD-AMP is a research implementation of conditional peptide sequence generation. It combines ESM-2 peptide embeddings, a variational autoencoder, and latent diffusion conditioned on AMP status and minimum inhibitory concentration (MIC). The architecture supports de novo generation and analog-based design.

## Repository contents

- **amp_ldm/** — model, training, sampling, evaluation scripts, and framework tests.
- **data/** — local training inputs and the AMP and MIC evaluation splits.
- **checkpoints/diff_scaled/diff_final.pt** — the scaled diffusion checkpoint referenced by the checked-in ablation scripts. This file is managed by Git LFS.

The input CSV files derive from data assembled from GRAMPA, DRAMP, and UniProt/Swiss-Prot. AMP and MIC CSV splits are prepared project inputs, distinct from the original source databases.

## Setup

Use Python 3.10 or later in a virtual environment. Install a PyTorch build appropriate for the system, followed by the repository dependencies.

    git lfs install
    git lfs pull
    python -m pip install -r requirements.txt

Run CLI help and the framework tests from the repository root.

    python -m amp_ldm.scripts.train_ae --help
    python -m amp_ldm.scripts.train_diffusion --help
    python -m amp_ldm.scripts.generate --help
    python -m pytest amp_ldm/tests

Training proceeds through autoencoder fitting, latent encoding, and diffusion fitting. The relevant entry points are train_ae and the encode and train subcommands of train_diffusion. The compute_latent_scale module reads the encoded latents to calculate the scale used by diffusion training. The tracked diffusion checkpoint can be supplied to the generation CLI; training a new checkpoint starts from the included CSV inputs.

The ESM-2 encoder is downloaded by Transformers on first use. Generated caches, repeated checkpoints, presentation files, manuscript drafts, and raw simulation archives are outside this distribution.
