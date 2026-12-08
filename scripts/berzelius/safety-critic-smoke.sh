#!/bin/bash
#SBATCH --job-name=ogf_safety_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ogf_safety_smoke_%j.out
#SBATCH --error=ogf_safety_smoke_%j.err
#
# Submit from the checkout root:
#   sbatch scripts/berzelius/safety-critic-smoke.sh
#
# This is an online active-hazard critic smoke test. PPO remains stock PPO:
# the standalone critic learns persistent simulator hazards but never affects
# actor/task updates.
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

run_dir="experiments/safety_critic_smoke_${SLURM_JOB_ID}"
mkdir -p "$run_dir"

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=safety_critic_smoke_${SLURM_JOB_ID}" \
    vec.backend=Serial \
    vec.num_envs=2 \
    vec.batch_size=2 \
    env.num_agents=64 \
    train.total_timesteps=8192 \
    train.batch_size=2048 \
    train.minibatch_size=1024 \
    train.bptt_horizon=16 \
    train.compile=false \
    safety.enabled=true
