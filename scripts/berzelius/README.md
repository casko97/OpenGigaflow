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
| Full-budget runs from scratch on one fat node (8 GPUs) each, chained 72 h jobs, then both evals (dry run first; `TEST=1` for the two 2 h node-check links) | `ARMS="default penalty critic" bash scripts/berzelius/risk-scratch-full.sh`, then the same with `CONFIRM=1` | 16 per hour per run; 64 for `TEST=1` |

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

## nuPlan Val14 co-simulation

The nuPlan closed-loop eval (`scripts/slurm/eval_nuplan.sh`), set up for Berzelius. It reads the shared nuPlan copy in `/proj/common-datasets/nuPlan/v1.1`, using the val logs in `splits/val/` and the maps. Everything else goes in `/proj/rpl-soro/users/x_carsk/nuplan_cosim` (`COSIM_ROOT`). The conda env is packed into a single file because the project's file quota is nearly full. The planner runs on CPU, so these jobs use `berzelius-cpu`, where 16 cores cost 1 GPU-h per hour.

| Step | Command | Cost |
|---|---|---|
| Once: build CaRL's `carl_nuplan` env (CPU torch), check that the planner imports in it, and pack it to `envs/carl_nuplan.tar.gz` | `sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-env-build.sh` | 2 |
| Once: convert the four city maps to `city_bins/nuplan__<map>.bin` with py123d and py123d_flow | `sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-city-bins.sh` | 2 |
| Val14 eval of one run, reactive and non-reactive | `RUN_DIR=experiments/<run> sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-val14-eval.sh` | 8 per hour (one whole CPU node) |

For a 10-scenario smoke test, prefix the eval with `WORKER=sequential LIMIT_TOTAL_SCENARIOS=10 EVAL_TAG=_smoke`. That takes about 10 minutes per challenge. Results go to `$RUN_DIR/eval/nuplan_val14[_nonreactive]_*`, as `overview.csv` (CLS and sub-metrics) and `scenarios.csv` (one row per scenario).
