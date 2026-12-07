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

## Train

`RUN_NAME=baseline sbatch -A <account> scripts/berzelius/full-training.sh`

## Profiling

### One gpu: 

``` bash
sbatch -A berzelius-2026-211 scripts/berzelius/one-gpu-load-profiling.sh
```

### Multi gpu: 
``` bash
sbatch -A berzelius-2026-211 scripts/berzelius/multi-gpu-load-profiling.sh
```

The effective PPO training settings remain unchanged, but each 393,216-sample minibatch is split into three 131,072-sample microbatches using gradient accumulation. This preserves the effective batch size, optimizer steps, and learning behavior, apart from minor floating-point differences.

While memory-safe, this approach introduces additional computational overhead and, in the 8-GPU run, three DDP gradient synchronizations per optimizer step. Consequently, GPU utilization may be lower and training time longer, making throughput measurements not directly comparable to the unmodified default configuration.

### Results

| Run | Avg. GPU utilization (active period) | Samples ≥90% GPU utilization | Peak VRAM |
|---|---:|---:|---:|
| One GPU | 63.6% | 50.0% | 45.4 GiB / 80 GiB |
| Eight GPUs | 56.6–59.5% per GPU | 45.5–47.4% per GPU | 45.5–45.7 GiB / 80 GiB |
