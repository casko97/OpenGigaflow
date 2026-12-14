#!/bin/bash
#SBATCH --job-name ogf_risk_eval
#SBATCH --nodes 1
#SBATCH --gpus 1
#SBATCH --constraint thin
#SBATCH --time 02:00:00
#SBATCH --output experiments/logs/risk_eval_%j.out
#SBATCH --error experiments/logs/risk_eval_%j.err
# Benchmark eval of a finished risk run's final_model.pt on one thin GPU (2 GPU-h at most). risk-train.sh already runs
# selfplay_fast after training; use this for a run that skipped it, or for another benchmark of
# opengigaflow/config/evaluation/benchmark.yaml. Results go to experiments/<RUN_NAME>/eval.
# Submit from the checkout root, once experiments/logs exists:
#   RUN_NAME=risk_ewaf_state_value_s1 sbatch -A berzelius-2026-211 scripts/berzelius/risk-eval.sh [hydra overrides...]
# Settings, from the environment:
#   RUN_NAME (required)        the run folder under experiments/
#   BENCHMARK (selfplay_fast)  selfplay (80,000 scenarios) needs far more than 2 h on one GPU: use scripts/slurm/eval_selfplay.sh
set -eo pipefail
RUN_NAME=${RUN_NAME:-}
BENCHMARK=${BENCHMARK:-selfplay_fast}
[ -n "$RUN_NAME" ] || { echo "set RUN_NAME to a run folder under experiments/" >&2; exit 2; }

source scripts/berzelius/job_env.sh || exit 1
set -u
MODEL_PATH=$PD/experiments/$RUN_NAME/final_model.pt
[ -f "$MODEL_PATH" ] || { echo "missing $MODEL_PATH" >&2; exit 1; }
echo "START TIME: $(date)  $BENCHMARK of $MODEL_PATH"
python -m opengigaflow.rl eval "$BENCHMARK" \
    load_model_path="$MODEL_PATH" \
    vec.num_envs="$SLURM_CPUS_PER_TASK" \
    eval.output_name="$RUN_NAME" \
    "$@"
echo "END TIME: $(date)"
