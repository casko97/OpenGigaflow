#!/bin/bash
#SBATCH --job-name=ogf_safety_q_eval
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ogf_safety_q_eval_%j.out
#SBATCH --error=ogf_safety_q_eval_%j.err
#
# Evaluate an action-conditioned standalone safety Q critic without changing
# driving actions. The trace includes selected-action warning metrics and
# action-choice diagnostics (risk rank and excess cost).
#
# Default: calibrate the Q critic's threshold on the first 16 of 64 self-play
# scenes and report the remaining 48. For a held-out replay run, set BENCHMARK,
# DT_SECONDS, and a frozen RISK_THRESHOLD; do not set CALIBRATION_SCENARIOS.
# Set RENDER_SCENARIOS=true to write interactive pages that show the executed
# action and the Q-shadow top-3 candidates. This renders every evaluated scene.
#
# Self-play example:
#   RUN_DIR=experiments/safety_q_critic_pilot_<job> sbatch scripts/berzelius/safety-q-critic-eval.sh
#
# Sampled-action example (collisions occur; matches the training policy):
#   RUN_DIR=experiments/safety_q_critic_pilot_<job> ACTION_SELECTION=sample \
#     sbatch scripts/berzelius/safety-q-critic-eval.sh
#
# Held-out WOD example:
#   RUN_DIR=experiments/safety_q_critic_pilot_<job> BENCHMARK=womd_multi \
#     NUM_SCENARIOS=64 SCENARIO_LENGTH=91 EVAL_AGENTS=128 DT_SECONDS=0.1 \
#     RISK_THRESHOLD=<frozen_threshold> sbatch scripts/berzelius/safety-q-critic-eval.sh
set -eo pipefail

if [[ -z "${RUN_DIR:-}" ]]; then
    echo "Set RUN_DIR to the action-Q critic training run directory" >&2
    exit 2
fi

export BENCHMARK=${BENCHMARK:-selfplay_fast}
export NUM_SCENARIOS=${NUM_SCENARIOS:-64}
export SCENARIO_LENGTH=${SCENARIO_LENGTH:-500}
export EVAL_AGENTS=${EVAL_AGENTS:-64}
export EVAL_WORKERS=${EVAL_WORKERS:-2}
export DT_SECONDS=${DT_SECONDS:-0.0667}
export ALERT_RATE=${ALERT_RATE:-0.075}
if [[ -z "${RISK_THRESHOLD:-}" && -z "${CALIBRATION_SCENARIOS+x}" ]]; then
    export CALIBRATION_SCENARIOS=16
fi

exec bash scripts/berzelius/safety-critic-eval.sh
