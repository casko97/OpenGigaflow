#!/bin/bash
#SBATCH --job-name=ogf_gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ogf_gpu_test_%j.out
#SBATCH --error=ogf_gpu_test_%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0
set -u

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_dir="experiments/gpu_test_${SLURM_JOB_ID}"
mkdir -p "$run_dir"

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=5 > "${run_dir}/gpu_usage.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=gpu_test_${SLURM_JOB_ID}" \
    vec.backend=Serial \
    vec.num_envs=2 \
    vec.batch_size=2 \
    env.num_agents=64 \
    train.total_timesteps=8192 \
    train.batch_size=2048 \
    train.minibatch_size=1024 \
    train.bptt_horizon=16 \
    train.compile=true
