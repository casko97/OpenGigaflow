# Berzelius Setup

**Useful commands.**
* `squeue -u $USER`
* `scancel -u "$USER"`
* `interactive -A berzelius-2026-XYZ -t 1:00:00 --gpus=1 --constraint thin`

## Setup instructions

1. Load modules `module load Miniforge3/24.7.1-2-hpc1-bdist` and `module load buildenv-gcccuda/12.1.1-gcc12.3.0`
2. Create venv: `mamba create --name opengigaflow.venv python=3.11`
3. Activate venv: `mamba activate opengigaflow.venv`
4. Setup torch and conda: `CONDA_OVERRIDE_CUDA=12.1 mamba install pytorch==2.10.0=cuda*`
5. Insall repo dependencies: `pip install -e . --no-build-isolation`
6. Build C extensions: `python setup.py build_ext --inplace --force`
7. Install cuda bindings: `pip install cuda-bindings`
8. Test run on one gpu (from interactive sesson): `SLURM_SUBMIT_DIR="$PWD" bash scripts/berzelius/one-gpu-test.sh`