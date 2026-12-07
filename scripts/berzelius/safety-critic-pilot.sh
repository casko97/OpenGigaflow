#!/bin/bash
#SBATCH --job-name=ogf_safety_pilot
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=128
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=ogf_safety_pilot_%j.out
#SBATCH --error=ogf_safety_pilot_%j.err
#
# Fine-tune the released policy with ordinary PPO while an independent safety
# critic trains online on the unfiltered rollout stream. Resource sizing matches
# experiments/one_gpu_profile_18636213: one 80 GB A100, 128 CPUs, 256 GB RAM,
# and 131,072 rows per GPU microbatch. The critic does not change the actor,
# task critic, actions, or PPO loss in this pilot.
#
# Submit from the checkout root:
#   sbatch scripts/berzelius/safety-critic-pilot.sh
#
# Optional: TOTAL_TIMESTEPS=200000000 sbatch scripts/berzelius/safety-critic-pilot.sh
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

source_model_path="weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
total_timesteps=${TOTAL_TIMESTEPS:-100000000}
run_dir="experiments/safety_critic_pilot_${SLURM_JOB_ID}"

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

python setup.py build_ext --inplace --force

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=safety_critic_pilot_${SLURM_JOB_ID}" \
    "load_model_path=${source_model_path}" \
    "train.total_timesteps=${total_timesteps}" \
    train.minibatch_size=131072 \
    train.max_minibatch_size=131072 \
    safety.enabled=true \
    safety.rollout_capacity=8 \
    safety.positive_fraction=0.5
