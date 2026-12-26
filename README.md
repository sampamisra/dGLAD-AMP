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

## Sequence-level predictors

The AMP classifier and the MIC regressor are trained and tested separately from
the diffusion model. Each `train_` script runs 10-fold cross-validation and then
refits a single model on all of the training data. Each `test_` script scores the
saved fold checkpoints on the held-out split and writes the metric tables and a
prediction file for the figures.

~~~shell
python -m amp_ldm.scripts.train_amp_classifier
python -m amp_ldm.scripts.test_amp_classifier --out results/amp_classifier

python -m amp_ldm.scripts.train_mic_regressor
python -m amp_ldm.scripts.test_mic_regressor --out results/mic_regressor
~~~

The classifier is trained on `data/AMP_train.csv` and tested on `data/AMP_test.csv`.
The regressor is trained on `data/MIC_train.csv` and tested on `data/MIC_test.csv`,
with the continuous `log10_MIC` column as the target. Checkpoints are written to
`model_B_fixed_same_eval/` and `model_mic_regression/`; pass `--ckpt-dir` to the
`test_` scripts to read them from elsewhere. Both `test_` scripts take `--help`.

## Data

`data/` contains training files and AMP and MIC benchmark splits derived from GRAMPA, DRAMP, and UniProt/Swiss-Prot. Run `python amp_ldm/tests/test_figure_s3.py` to check all 11 Figure S3 metrics from aggregate statistics. Individual predictions are excluded.
