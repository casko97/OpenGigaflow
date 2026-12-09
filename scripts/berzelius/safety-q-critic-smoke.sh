#!/bin/bash
#SBATCH --job-name=ogf_safety_q_smoke
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ogf_safety_q_smoke_%j.out
#SBATCH --error=ogf_safety_q_smoke_%j.err
#
# Train the standalone action-conditioned safety Q critic online while PPO
# fine-tunes the released policy. The Q critic predicts the discounted active
# hazard return for the executed discrete action; it never changes the actor,
# task critic, actions, or PPO loss.
#
# Submit from the checkout root:
#   sbatch scripts/berzelius/safety-q-critic-smoke.sh
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

source_model_path="weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
run_dir="experiments/safety_q_critic_smoke_${SLURM_JOB_ID}"

[[ -f "$source_model_path" ]] || { echo "Missing released checkpoint: $source_model_path" >&2; exit 1; }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$run_dir"

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
    -m opengigaflow.rl train \
    "train.data_dir=${run_dir}" \
    "run_name=safety_q_critic_smoke_${SLURM_JOB_ID}" \
    "load_model_path=${source_model_path}" \
    train.total_timesteps=8192 \
    vec.backend=Serial \
    vec.num_envs=2 \
    vec.batch_size=2 \
    env.num_agents=64 \
    train.batch_size=2048 \
    train.minibatch_size=1024 \
    train.bptt_horizon=16 \
    train.compile=false \
    safety.enabled=true \
    safety.discount=0.98 \
    safety.rollout_capacity=8 \
    safety.positive_fraction=0.5
