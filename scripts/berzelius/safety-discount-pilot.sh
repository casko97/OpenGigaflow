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
# Train three fresh standalone cost critics with different safety horizons;
# gamma_c = exp(-dt / horizon_seconds). PPO's train.gamma is unchanged, and the
# critic never changes the actor, task critic, actions, or PPO loss.
#
# Array candidates: horizon_seconds 1.5, 3.0 (the default) and 6.0. Compare
# them only after calibrating a separate fixed alert threshold per checkpoint.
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

horizons_seconds=(1.5 3.0 6.0)
array_task_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
[[ "$array_task_id" =~ ^[0-2]$ ]] || { echo "Unsupported array task: $array_task_id" >&2; exit 2; }
safety_horizon_seconds=${horizons_seconds[array_task_id]}
source_model_path="weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
total_timesteps=${TOTAL_TIMESTEPS:-100000000}
run_dir="experiments/safety_horizon_${safety_horizon_seconds}_${SLURM_ARRAY_JOB_ID}_${array_task_id}"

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
    "run_name=safety_horizon_${safety_horizon_seconds}_${SLURM_ARRAY_JOB_ID}_${array_task_id}" \
    "load_model_path=${source_model_path}" \
    "train.total_timesteps=${total_timesteps}" \
    train.minibatch_size=131072 \
    train.max_minibatch_size=131072 \
    safety.enabled=true \
    "safety.horizon_seconds=${safety_horizon_seconds}"
