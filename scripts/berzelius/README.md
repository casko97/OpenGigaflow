# Risk-aware PPO-Lagrangian on Berzelius

Jobs for the risk plan on the Ampere partition (A100s). Submit them from the checkout root after `mkdir -p experiments/logs`. They expect the `opengigaflow.venv` mamba env, used with `Miniforge3/24.7.1-2-hpc1-bdist` and `buildenv-gcccuda/12.1.1-gcc12.3.0`. Each job rebuilds the C extension when its sources have changed.

Costs below are the maximum, in thin-node GPU-h. The project account is shared and its monthly hours are almost spent, so run `projinfo` before submitting.

| Step | Command | Cost |
|---|---|---|
| 1. GPU check: unit tests, plus 15 epochs each with risk off, state-value + EWAF, and action-value + EWAF | `sbatch -A berzelius-2026-211 scripts/berzelius/risk-gpu-check.sh` | 1 |
| 2. Baselines: risk off, and the critic trained with λ off, each on one fat GPU like `one-gpu-load-profiling.sh` (dry run first) | `bash scripts/berzelius/risk-baselines.sh` (1.5B steps, 6 h), then the same with `CONFIRM=1` | 12 per job (1 fat GPU x 6 h) |
| 3. λ on vs off (dry run first) | `COST_LIMIT=<from step 2> bash scripts/berzelius/risk-sweep.sh`, then the same with `CONFIRM=1` | 48 per job; 240 with the defaults |
| Fine-tuning variants from the pretrained policy, with the disturbed eval (dry run first) | `ARMS="penalty4 nearmiss003" bash scripts/berzelius/risk-finetune.sh`, then the same with `CONFIRM=1` | about 4-5 per run |
| Eval of a finished run | `RUN_NAME=<run> sbatch -A berzelius-2026-211 scripts/berzelius/risk-eval.sh` | 2 |

Compare the runs with `python scripts/berzelius/risk_summary.py experiments/<run> ...`. It prints, for each run:
- SPS
- collision and offroad rates
- the risk estimate and its cost rates
- λ and the threshold
- the critic's explained variance

What to read off each step:
- **Step 1:** whether every run finishes, the SPS of the two risk runs relative to `risk_off`, and the peak GPU memory. The check runs at the training runs' per-rank scale. If it runs out of memory on 40 GB, run training on fat nodes instead: add `-C fat` to the `sbatch` line (fat costs 2 GPU-h per hour, so halve `--gpus` to keep the cost) and set `MAX_MINIBATCH=131072`.
- **Step 2:** whether `critic_only` reaches positive `risk_critic_explained_variance_latent`, and where `risk_estimate` settles. That value sets `COST_LIMIT` for step 3.
- **Before step 3:** set `TOTAL_TIMESTEPS` (default 2e9) from step 1's SPS so that a run finishes within its wall time. Submitting the same `RUN_NAME` again resumes the run from its `trainer_state.pt`.
