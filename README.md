# dGLAD-AMP

**Dual Guided Latent Diffusion Model for Antimicrobial Peptide Generation**

## Setup

You need Python, Git, and [Git LFS](https://git-lfs.com/).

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

## Use the trained model

The included model is `checkpoints/diff_scaled/diff_final.pt` (about 190 MB via Git LFS). Supply this file with `--ckpt` in the generation CLI. Model initialization retrieves the ESM-2 files from Hugging Face on first use.

~~~shell
python -m amp_ldm.scripts.generate de_novo --help
python -m amp_ldm.scripts.generate analog --help
~~~

The analog command takes a seed file with one peptide sequence per line. The CLI expects its MIC condition on the normalized model scale, rather than as a raw concentration.

## Training workflow

~~~shell
python -m amp_ldm.scripts.train_ae --help
python -m amp_ldm.scripts.train_diffusion encode --help
python -m amp_ldm.scripts.compute_latent_scale --help
python -m amp_ldm.scripts.train_diffusion train --help
~~~

## Data

`data/` contains training files and AMP and MIC benchmark splits derived from GRAMPA, DRAMP, and UniProt/Swiss-Prot. Run `python amp_ldm/tests/test_figure_s3.py` to check all 11 Figure S3 metrics from aggregate statistics. Individual predictions are excluded.
