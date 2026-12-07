#!/bin/bash
#SBATCH --job-name=ogf_train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=2-00:00
#SBATCH --output=ogf_train_%j.out
#SBATCH --error=ogf_train_%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0
set -u

if [[ -z "${RUN_NAME:-}" || "${RUN_NAME}" == */* || "${RUN_NAME}" == . || "${RUN_NAME}" == .. ]]; then
    echo "Set RUN_NAME to a simple run-directory name, for example: RUN_NAME=baseline sbatch $0" >&2
    exit 2
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_dir="experiments/${RUN_NAME}"
mkdir -p "$run_dir"

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=5 > "${run_dir}/gpu_usage.csv" &
gpu_monitor_pid=$!
trap 'kill "$gpu_monitor_pid" 2>/dev/null || true' EXIT

# Keep the default training configuration. The logical PPO minibatch stays at 393,216
# samples; its three 131,072-sample accumulation microbatches fit in 80 GB A100 VRAM.
torchrun --standalone --nnodes=1 --nproc-per-node=8 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=${RUN_NAME}" \
    train.max_minibatch_size=131072
