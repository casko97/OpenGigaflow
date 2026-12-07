#!/bin/bash
#SBATCH --job-name=ogf_multi_gpu_profile
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --constraint=fat
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=ogf_multi_gpu_profile_%j.out
#SBATCH --error=ogf_multi_gpu_profile_%j.err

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

run_dir="experiments/multi_gpu_profile_${SLURM_JOB_ID}"
mkdir -p "$run_dir"

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=1 > "${run_dir}/gpu_usage.csv" &
gpu_monitor_pid=$!

while true; do
    printf '%s ' "$(date --iso-8601=seconds)"
    sstat --allsteps --noheader --format=JobID,AveCPU,AveRSS,MaxRSS -j "${SLURM_JOB_ID}" 2>/dev/null || true
    sleep 5
done > "${run_dir}/slurm_usage.csv" &
slurm_monitor_pid=$!
trap 'kill "$gpu_monitor_pid" "$slurm_monitor_pid" 2>/dev/null || true' EXIT

# All vec, environment, and logical PPO sizing is inherited from the default config.
# Split its 393,216-sample PPO minibatch into three GPU-memory-safe accumulation microbatches.
# The first rollout warms up torch.compile; the next two provide steady-state profiling samples.
torchrun --standalone --nnodes=1 --nproc-per-node=8 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=multi_gpu_profile_${SLURM_JOB_ID}" \
    train.max_minibatch_size=131072 \
    train.stop_after_epochs=3
