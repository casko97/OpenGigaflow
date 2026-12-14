#!/bin/bash
#SBATCH --job-name ogf_risk_gpu_check
#SBATCH --nodes 1
#SBATCH --gpus 1
#SBATCH --constraint thin
#SBATCH --time 01:00:00
#SBATCH --output experiments/logs/risk_gpu_check_%j.out
#SBATCH --error experiments/logs/risk_gpu_check_%j.err
# Step 1 of the risk plan: does the risk code run on an A100 (bf16, torch.compile, fused slot encoder), and what does it
# cost in SPS and memory? Runs the GPU unit tests, then three short trainings of EPOCHS epochs each at the default per-rank
# scale (128 envs x 1024 agents x 128 steps): risk off, state_value + EWAF lambda, action_value + EWAF lambda.
# An out-of-memory failure here means the training runs need -C fat (see README.md). Cost: 1 thin GPU-h at most.
# Submit from the checkout root, once experiments/logs exists:
#   sbatch -A berzelius-2026-211 scripts/berzelius/risk-gpu-check.sh
# Settings, from the environment:
#   EPOCHS (5)           PPO epochs per training
#   NUM_ENVS (128)       env workers per rank, the config default the training runs use
#   MAX_MINIBATCH (65536)  accumulation microbatch: the logical 393,216-row minibatch does not fit 40 GB at once
set -eo pipefail
EPOCHS=${EPOCHS:-5}
NUM_ENVS=${NUM_ENVS:-128}
MAX_MINIBATCH=${MAX_MINIBATCH:-65536}

source scripts/berzelius/job_env.sh || exit 1
set -u
check_dir=$PD/experiments/risk_gpu_check_${SLURM_JOB_ID}
start_gpu_monitor "$check_dir"

echo "== unit tests on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
python -m pytest -q tests/unit_tests/test_risk_config.py tests/unit_tests/test_risk_critic.py \
    tests/unit_tests/test_risk_returns.py tests/unit_tests/test_risk_lagrangian.py \
    tests/unit_tests/test_fused_slot_encoder.py tests/unit_tests/test_ppo_accumulation.py || echo "UNIT TESTS FAILED"

run_check() {
    local name=$1
    shift
    local start
    start=$(date +%s)
    echo "== $name"
    python -m opengigaflow.rl train \
        train.data_dir="$check_dir/$name" \
        run_name="$name" \
        tb=true \
        vec.num_envs="$NUM_ENVS" \
        train.max_minibatch_size="$MAX_MINIBATCH" \
        train.stop_after_epochs="$EPOCHS" \
        train.checkpoint_interval="$EPOCHS" \
        "$@" > "$check_dir/$name.log" 2>&1 || { echo "$name FAILED, see $check_dir/$name.log"; tail -30 "$check_dir/$name.log"; return 0; }
    echo "$name: $EPOCHS epochs in $(($(date +%s) - start)) s (log $check_dir/$name.log, tensorboard $check_dir/$name)"
}

run_check risk_off
run_check state_value_ewaf risk.enabled=true risk.critic_type=state_value \
    risk.lagrangian.enabled=true risk.lagrangian.threshold_mode=ewaf
run_check action_value_ewaf risk.enabled=true risk.critic_type=action_value \
    risk.lagrangian.enabled=true risk.lagrangian.threshold_mode=ewaf
echo "peak GPU memory: $(awk -F', ' 'NR > 1 {sub(/ MiB/, "", $6); if ($6 > peak) peak = $6} END {print peak}' "$check_dir/gpu_usage.csv") MiB"
echo "SPS per run: python scripts/berzelius/risk_summary.py $check_dir"
