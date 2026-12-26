# dGLAD-AMP

**Dual Guided Latent Diffusion Model for Antimicrobial Peptide Generation**

dGLAD-AMP supports de novo peptide sequence generation and analog-based design. It embeds sequences with ESM-2, compresses the embeddings with a variational autoencoder (VAE), and conditions latent diffusion on antimicrobial peptide (AMP) status and minimum inhibitory concentration (MIC).

## Setup

You need Python, Git, and [Git LFS](https://git-lfs.com/). The released checkpoint was trained on a GPU. To train dGLAD-AMP on a GPU, install a PyTorch build compatible with your GPU.

~~~shell
git lfs install
git clone https://github.com/sampamisra/dGLAD-AMP.git
cd dGLAD-AMP
git lfs pull
python -m venv .venv
~~~

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in bash. Install the dependencies and run the framework tests from the repository root.

~~~shell
python -m pip install -r requirements.txt
python -m pytest amp_ldm/tests -q
~~~

The framework tests passed on CPU with Python 3.12.

## Use the trained model

The included model is `checkpoints/diff_scaled/diff_final.pt` (about 190 MB via Git LFS). Supply this file with `--ckpt` in the generation CLI. The checkpoint contains the model configuration and weights, including the trained latent scale. You can use it without training a separate autoencoder. Model initialization retrieves the ESM-2 files from Hugging Face on first use.

~~~shell
python -m amp_ldm.scripts.generate de_novo --help
python -m amp_ldm.scripts.generate analog --help
~~~

The analog command takes a seed file with one peptide sequence per line. The CLI expects its MIC condition on the normalized model scale, rather than as a raw concentration. Generated sequences and their predicted properties are computational outputs; experimental measurements come from separate assays.

## Training workflow

1. Fit the VAE with `amp_ldm.scripts.train_ae`. It reads the CSV inputs below and writes an autoencoder checkpoint.
2. Use `amp_ldm.scripts.train_diffusion encode` with that checkpoint to produce the training and validation latent files.
3. Run `amp_ldm.scripts.compute_latent_scale` on the training latent file. Pass the reported scale as `--latent_scale` to `amp_ldm.scripts.train_diffusion train` with the autoencoder checkpoint and both latent files.

~~~shell
python -m amp_ldm.scripts.train_ae --help
python -m amp_ldm.scripts.train_diffusion encode --help
python -m amp_ldm.scripts.compute_latent_scale --help
python -m amp_ldm.scripts.train_diffusion train --help
~~~

## Data included

| Files under `data/` | Role | Columns used |
| --- | --- | --- |
| `mic_data.csv` | MIC input for model training | sequence, value (log10 MIC, see unit note below) |
| `unlabelled_positive.csv`, `unlabelled_negative.csv` | AMP-positive and AMP-negative training inputs | Sequence (class comes from the input file) |
| `Uniprot_0_25_train.csv`, `Uniprot_0_25_val.csv` | Unlabeled background sequence splits | Sequence |
| `AMP_train.csv`, `AMP_test.csv` | Prepared AMP classification benchmark splits | Sequence, Label |
| `MIC_train.csv`, `MIC_test.csv` | Prepared MIC benchmark splits | Sequence, `log10_MIC`, Label |

The training inputs are project-prepared tables based on GRAMPA, DRAMP, and UniProt/Swiss-Prot. The AMP and MIC benchmark splits are separate files and are not inputs to the default training commands.

### Benchmark reporting

| Dataset | Training rows | Distinct training sequences | Test rows | Exact train/test sequence matches |
| --- | ---: | ---: | ---: | ---: |
| AMP | 20,035 | 20,034 | 2,227 | 0 |
| MIC | 3,099 | 3,099 | 345 | 0 |

The AMP training CSV contains one duplicate row. Counts refer to the files as released. The overlap check compares exact sequence strings within each benchmark. It does not establish independence from the broader generative training data.

The released files include benchmark labels. The per-example ensemble predictions used to calculate classifier and regression performance are absent from this release. The framework tests do not reproduce those performance estimates.

**Unit note.** The CSV columns do not specify the concentration unit. All 3,444 benchmark MIC values agree with the corresponding log10 values in `mic_data.csv` within 0.00001. This numerical agreement alone cannot establish the original unit. The mass concentration labels in code comments require confirmation against the source metadata.

## Repository layout and scope

- **amp_ldm/models**, **amp_ldm/diffusion**, and **amp_ldm/data** contain the model, samplers, and data loaders.
- **amp_ldm/scripts** contains training, generation, novelty analysis, and ablation utilities.
- **amp_ldm/tests** contains framework tests that do not require the pretrained checkpoint or an ESM-2 download.
- **data** and **checkpoints** contain the included CSV inputs and tracked model checkpoint.

This repository covers the computational workflow. Manuscript drafts, slide decks, intermediate checkpoints, generated caches, and raw experimental and simulation files are outside its scope.
