#!/bin/bash
#SBATCH --job-name=ogf_safety_eval
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ogf_safety_eval_%j.out
#SBATCH --error=ogf_safety_eval_%j.err
#
# Submit from the checkout root, for example:
#   RUN_DIR=experiments/safety_critic_smoke_18644909 sbatch scripts/berzelius/safety-critic-eval.sh
#
# This evaluates a safety-enabled checkpoint without changing its actions, then
# analyzes the trace written by evaluation. Override BENCHMARK, NUM_SCENARIOS,
# SCENARIO_LENGTH, or ALERT_RATE for a larger diagnostic run. Set
# CALIBRATION_SCENARIOS to fit a checkpoint-specific threshold on the first
# scenes and test it on the remainder. Set RISK_THRESHOLD only to apply a
# previously calibrated threshold to an independent held-out trace. Set
# ACTION_SELECTION=sample to evaluate the stochastic policy the critic trained on.
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

run_dir=${RUN_DIR:?Set RUN_DIR to the training run directory}
model_path="${run_dir}/final_model.pt"
safety_critic_path="${run_dir}/safety_critic_final_model.pt"
benchmark=${BENCHMARK:-selfplay_fast}
num_scenarios=${NUM_SCENARIOS:-250}
scenario_length=${SCENARIO_LENGTH:-500}
eval_agents=${EVAL_AGENTS:-64}
eval_workers=${EVAL_WORKERS:-2}
render_scenarios=${RENDER_SCENARIOS:-false}
action_selection=${ACTION_SELECTION:-mean}
eval_dt=${DT_SECONDS:-null}
alert_rate=${ALERT_RATE:-0.05}
risk_threshold=${RISK_THRESHOLD:-}
calibration_scenarios=${CALIBRATION_SCENARIOS:-}
output_subdir="safety_critic_${SLURM_JOB_ID}"
output_dir_name="safety_critic_eval"
trace_path="${run_dir}/${output_dir_name}/${benchmark}/${output_subdir}/safety_critic_trace.npz"

[[ -f "$model_path" ]] || { echo "Missing checkpoint: $model_path" >&2; exit 1; }
[[ -f "$safety_critic_path" ]] || { echo "Missing safety critic: $safety_critic_path" >&2; exit 1; }
[[ "$benchmark" =~ ^[A-Za-z0-9_]+$ ]] || { echo "BENCHMARK must contain only letters, digits, and underscores" >&2; exit 2; }
[[ "$num_scenarios" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_SCENARIOS must be a positive integer" >&2; exit 2; }
[[ "$scenario_length" =~ ^[1-9][0-9]*$ ]] || { echo "SCENARIO_LENGTH must be a positive integer" >&2; exit 2; }
[[ "$eval_agents" =~ ^[1-9][0-9]*$ ]] || { echo "EVAL_AGENTS must be a positive integer" >&2; exit 2; }
[[ "$eval_workers" =~ ^[1-9][0-9]*$ ]] || { echo "EVAL_WORKERS must be a positive integer" >&2; exit 2; }
[[ "$render_scenarios" == "true" || "$render_scenarios" == "false" ]] || { echo "RENDER_SCENARIOS must be true or false" >&2; exit 2; }
[[ "$action_selection" =~ ^(sample|mode|mean)$ ]] || { echo "ACTION_SELECTION must be sample, mode, or mean" >&2; exit 2; }
[[ "$eval_dt" == "null" || "$eval_dt" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || { echo "DT_SECONDS must be a positive decimal" >&2; exit 2; }
[[ "$alert_rate" =~ ^(0?[.][0-9]+|1([.]0*)?)$ ]] || { echo "ALERT_RATE must be in (0, 1]" >&2; exit 2; }
if [[ -n "$risk_threshold" && ! "$risk_threshold" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]]; then
    echo "RISK_THRESHOLD must be a non-negative decimal" >&2
    exit 2
fi
if [[ -n "$calibration_scenarios" && ! "$calibration_scenarios" =~ ^[1-9][0-9]*$ ]]; then
    echo "CALIBRATION_SCENARIOS must be a positive integer" >&2
    exit 2
fi
if [[ -n "$calibration_scenarios" && "$calibration_scenarios" -ge "$num_scenarios" ]]; then
    echo "CALIBRATION_SCENARIOS must be smaller than NUM_SCENARIOS" >&2
    exit 2
fi
if [[ -n "$risk_threshold" && -n "$calibration_scenarios" ]]; then
    echo "RISK_THRESHOLD and CALIBRATION_SCENARIOS cannot be combined" >&2
    exit 2
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

python -m opengigaflow.rl eval "$benchmark" \
    "load_model_path=${model_path}" \
    "eval.num_scenarios=${num_scenarios}" \
    "eval.num_agents=${eval_agents}" \
    "vec.num_envs=${eval_workers}" \
    "eval.dt=${eval_dt}" \
    "eval.action_selection=${action_selection}" \
    "env.scenario_length=${scenario_length}" \
    "eval.output_dir_name=${output_dir_name}" \
    "eval.output_subdir=${output_subdir}" \
    "eval.render_scenarios=${render_scenarios}" \
    "eval.render_filter=null" \
    "eval.capture_observations=false"

[[ -f "$trace_path" ]] || { echo "Expected trace was not written: $trace_path" >&2; exit 1; }
analysis_args=()
if [[ -n "$risk_threshold" ]]; then
    analysis_args+=(--risk-threshold="$risk_threshold")
fi
if [[ -n "$calibration_scenarios" ]]; then
    analysis_args+=(
        --calibration-scenarios="$calibration_scenarios"
        --calibration-alert-rate="$alert_rate"
        --scenario-length-steps="$scenario_length"
        --agents-per-worker="$eval_agents"
        --workers="$eval_workers"
    )
fi
python scripts/eval/analyze_safety_critic_trace.py "$trace_path" "${analysis_args[@]}"
