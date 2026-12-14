#!/bin/bash
#SBATCH --job-name=ogf_safety_discount
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=128
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=ogf_safety_discount_%A_%a.out
#SBATCH --error=ogf_safety_discount_%A_%a.err
#
# Train three fresh standalone critics with shorter safety-only future-hazard
# discounts. PPO reward/value discount remains train.gamma=0.999, and the
# critic never changes the actor, task critic, actions, or PPO loss.
#
# Array candidates: 0.98 (about 2.3 s half-life), 0.99 (4.6 s), and
# 0.995 (9.2 s). Compare them against the completed 0.999 baseline only after
# calibrating a separate fixed alert threshold for each checkpoint.
#
# Submit from the checkout root:
#   sbatch scripts/berzelius/safety-discount-pilot.sh
#
# Optional: TOTAL_TIMESTEPS=200000000 sbatch scripts/berzelius/safety-discount-pilot.sh
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

discounts=(0.98 0.99 0.995)
array_task_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
[[ "$array_task_id" =~ ^[0-2]$ ]] || { echo "Unsupported array task: $array_task_id" >&2; exit 2; }
safety_discount=${discounts[array_task_id]}
source_model_path="weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
total_timesteps=${TOTAL_TIMESTEPS:-100000000}
run_dir="experiments/safety_discount_${safety_discount}_${SLURM_ARRAY_JOB_ID}_${array_task_id}"

[[ -f "$source_model_path" ]] || { echo "Missing released checkpoint: $source_model_path" >&2; exit 1; }
[[ "$total_timesteps" =~ ^[1-9][0-9]*$ ]] || { echo "TOTAL_TIMESTEPS must be a positive integer" >&2; exit 2; }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$run_dir"

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=5 > "${run_dir}/gpu_usage.csv" &
gpu_monitor_pid=$!
trap 'kill "$gpu_monitor_pid" 2>/dev/null || true' EXIT

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=safety_discount_${safety_discount}_${SLURM_ARRAY_JOB_ID}_${array_task_id}" \
    "load_model_path=${source_model_path}" \
    "train.total_timesteps=${total_timesteps}" \
    train.minibatch_size=131072 \
    train.max_minibatch_size=131072 \
    safety.enabled=true \
    "safety.discount=${safety_discount}" \
    safety.rollout_capacity=8 \
    safety.positive_fraction=0.5
