#!/bin/bash
# Step 3 of the risk plan: submits one risk-train.sh job per arm and seed, all with the same TOTAL_TIMESTEPS.
# Run on the login node from the checkout root. Prints the jobs and their GPU-h first and submits only with CONFIRM=1:
#   COST_LIMIT=0.05 bash scripts/berzelius/risk-sweep.sh              # dry run
#   COST_LIMIT=0.05 CONFIRM=1 bash scripts/berzelius/risk-sweep.sh    # submit
# Settings, from the environment:
#   COST_LIMIT (required)  threshold for fixed, starting threshold for ewma and ewaf: from step 2's losses/risk_estimate
#   ARMS ("baseline fixed:state_value ewaf:state_value fixed:action_value ewaf:action_value")  arm[:critic_type];
#                        arms: baseline, critic_only, fixed, ewma, ewaf (see risk-train.sh)
#   SEEDS ("1")          e.g. "1 2 3"; one seed per arm is a first look, not a result
#   EXCLUDE_HAZARD_REWARDS (0), TOTAL_TIMESTEPS  passed to every job (see risk-train.sh)
#   GPUS (4), HOURS (12)  per job: each job costs up to GPUS x HOURS GPU-h on thin nodes, twice that on fat
#   NODE_TYPE (thin)     thin | fat (fat when step 1 ran out of memory on 40 GB; also sets MAX_MINIBATCH=131072)
#   WANDB (0)            1: log to wandb too; export WANDB_API_KEY first (read -rs keeps it out of the history)
#   RUN_TAG              optional label added to every run name, e.g. long, so reruns start fresh
#   ACCOUNT (berzelius-2026-211)
set -euo pipefail
COST_LIMIT=${COST_LIMIT:-}
ARMS=${ARMS:-baseline fixed:state_value ewaf:state_value fixed:action_value ewaf:action_value}
SEEDS=${SEEDS:-1}
EXCLUDE_HAZARD_REWARDS=${EXCLUDE_HAZARD_REWARDS:-0}
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-2000000000}
GPUS=${GPUS:-4}
HOURS=${HOURS:-12}
NODE_TYPE=${NODE_TYPE:-thin}
ACCOUNT=${ACCOUNT:-berzelius-2026-211}
CONFIRM=${CONFIRM:-0}
WANDB=${WANDB:-0}
RUN_TAG=${RUN_TAG:-}
[ -n "$COST_LIMIT" ] || { echo "set COST_LIMIT (from step 2's losses/risk_estimate)" >&2; exit 2; }
case "$NODE_TYPE" in thin) cost_per_gpu_hour=1 max_minibatch=65536 ;; fat) cost_per_gpu_hour=2 max_minibatch=131072 ;;
    *) echo "NODE_TYPE must be thin or fat" >&2; exit 2 ;; esac
[ -f setup.py ] || { echo "run from the OpenGigaflow checkout root" >&2; exit 2; }
if [ "$WANDB" = 1 ] && [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs api.wandb.ai ~/.netrc; then
    echo "WANDB=1 needs WANDB_API_KEY in the environment or a stored 'wandb login'" >&2; exit 2
fi
mkdir -p experiments/logs

job_count=0
for arm_spec in $ARMS; do
    for seed in $SEEDS; do
        arm=${arm_spec%%:*}
        critic_type=state_value
        [ "$arm_spec" = "$arm" ] || critic_type=${arm_spec#*:}
        hazard=$EXCLUDE_HAZARD_REWARDS
        [ "$arm" = baseline ] && hazard=0
        job_count=$((job_count + 1))
        echo "ARM=$arm CRITIC_TYPE=$critic_type SEED=$seed EXCLUDE_HAZARD_REWARDS=$hazard"
        [ "$CONFIRM" = 1 ] || continue
        ARM=$arm CRITIC_TYPE=$critic_type SEED=$seed COST_LIMIT=$COST_LIMIT EXCLUDE_HAZARD_REWARDS=$hazard WANDB=$WANDB RUN_TAG=$RUN_TAG \
            TOTAL_TIMESTEPS=$TOTAL_TIMESTEPS MAX_MINIBATCH=$max_minibatch \
            sbatch -A "$ACCOUNT" --gpus "$GPUS" --constraint "$NODE_TYPE" --time "$HOURS:00:00" scripts/berzelius/risk-train.sh
    done
done
echo "$job_count jobs x $GPUS $NODE_TYPE GPUs x $HOURS h = up to $((job_count * GPUS * HOURS * cost_per_gpu_hour)) GPU-h"
echo "wandb: $([ "$WANDB" = 1 ] && echo on || echo off)  run tag: ${RUN_TAG:-none}"
[ "$CONFIRM" = 1 ] || echo "dry run: nothing submitted (CONFIRM=1 submits; check projinfo for the hours left first)"
