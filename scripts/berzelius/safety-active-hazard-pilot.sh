#!/bin/bash
#SBATCH --job-name=ogf_active_hazard_pilot
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=128
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=ogf_active_hazard_pilot_%j.out
#SBATCH --error=ogf_active_hazard_pilot_%j.err
#
# Train a fresh standalone safety critic on persistent simulator active hazards
# while ordinary PPO fine-tunes the released actor. The critic does not affect
# actor/task-critic optimization, actions, or the PPO loss.
#
# Resources match experiments/one_gpu_profile_18636213 and the completed
# one-time-cost pilot: one 80 GB A100, 128 CPUs, 256 GB RAM, and 131,072 rows
# per GPU microbatch. The previous pilot's critic must not be resumed because
# it used the old one-time event target.
#
# Submit from the checkout root:
#   sbatch scripts/berzelius/safety-active-hazard-pilot.sh
#
# Optional: TOTAL_TIMESTEPS=200000000 sbatch scripts/berzelius/safety-active-hazard-pilot.sh
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

source_model_path="weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
total_timesteps=${TOTAL_TIMESTEPS:-100000000}
run_dir="experiments/safety_active_hazard_pilot_${SLURM_JOB_ID}"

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
    "run_name=safety_active_hazard_pilot_${SLURM_JOB_ID}" \
    "load_model_path=${source_model_path}" \
    "train.total_timesteps=${total_timesteps}" \
    train.minibatch_size=131072 \
    train.max_minibatch_size=131072 \
    safety.enabled=true \
    safety.rollout_capacity=8 \
    safety.positive_fraction=0.5
