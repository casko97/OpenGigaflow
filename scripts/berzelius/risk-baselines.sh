#!/bin/bash
# Step 2 of the risk plan: submits the baseline (risk off) and critic_only (risk critic, lambda off) training runs,
# on the allocation of berzelius-setup's one-gpu-load-profiling.sh: one fat GPU (A100 80 GB, 16 cores, 256 GB) and the
# default training config with 131,072-sample accumulation microbatches (45 GiB peak there, too much for thin nodes).
# Both arms run the same TOTAL_TIMESTEPS so they compare.
# Run on the login node from the checkout root. Prints the jobs and their GPU-h first and submits only with CONFIRM=1:
#   bash scripts/berzelius/risk-baselines.sh              # dry run
#   CONFIRM=1 bash scripts/berzelius/risk-baselines.sh    # submit
# Settings, from the environment:
#   TOTAL_TIMESTEPS (1500000000)  agent steps per run; at least one epoch (EPOCH_AGENT_STEPS, 16,777,216 by default)
#   SPS_PER_GPU          optional: the slower (critic_only) run's SPS; replaces HOURS with one derived from it
#   HOURS (6)            wall time per job when SPS_PER_GPU is unset
#   SPEED_MARGIN (0.8)   share of the check's SPS assumed when deriving HOURS
#   EVAL_HOURS (1)       wall time added for the selfplay_fast eval after training
#   ARMS ("baseline critic_only:state_value")  arm[:critic_type]; add critic_only:action_value to fit that critic too
#   SEEDS ("1")          e.g. "1 2 3"
#   NODE_TYPE (fat)      fat (80 GB, 2 GPU-h per hour) | thin (40 GB, 1 GPU-h per hour, 65,536-sample microbatches)
#   EPOCH_AGENT_STEPS (16777216)  vec.num_envs x env.num_agents x train.bptt_horizon of the default config
#   WANDB (0)            1: log to wandb too; export WANDB_API_KEY first (read -rs keeps it out of the history)
#   RUN_TAG              optional label added to every run name, e.g. long, so reruns start fresh
#   ACCOUNT (berzelius-2026-211)
# A job that runs out of wall time resumes from its trainer_state.pt when the same command is submitted again.
set -euo pipefail
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-1500000000}
SPS_PER_GPU=${SPS_PER_GPU:-}
HOURS=${HOURS:-6}
SPEED_MARGIN=${SPEED_MARGIN:-0.8}
EVAL_HOURS=${EVAL_HOURS:-1}
ARMS=${ARMS:-baseline critic_only:state_value}
SEEDS=${SEEDS:-1}
NODE_TYPE=${NODE_TYPE:-fat}
EPOCH_AGENT_STEPS=${EPOCH_AGENT_STEPS:-16777216}
ACCOUNT=${ACCOUNT:-berzelius-2026-211}
CONFIRM=${CONFIRM:-0}
WANDB=${WANDB:-0}
RUN_TAG=${RUN_TAG:-}
GPUS=1
MAX_JOB_HOURS=72

[ -f setup.py ] || { echo "run from the OpenGigaflow checkout root" >&2; exit 2; }
case "$NODE_TYPE" in fat) gpu_hour_cost=2 max_minibatch=131072 memory=256G ;; thin) gpu_hour_cost=1 max_minibatch=65536 memory=128G ;;
    *) echo "NODE_TYPE must be thin or fat" >&2; exit 2 ;; esac
[ "$TOTAL_TIMESTEPS" -gt 0 ] 2>/dev/null || { echo "set TOTAL_TIMESTEPS to a positive integer (got '$TOTAL_TIMESTEPS')" >&2; exit 2; }
if [ "$TOTAL_TIMESTEPS" -lt "$EPOCH_AGENT_STEPS" ]; then
    echo "TOTAL_TIMESTEPS=$TOTAL_TIMESTEPS is less than one epoch ($EPOCH_AGENT_STEPS agent steps): the LR schedule needs one" >&2
    exit 2
fi
epoch_count=$((TOTAL_TIMESTEPS / EPOCH_AGENT_STEPS))
if [ -n "$SPS_PER_GPU" ]; then
    HOURS=$(awk -v steps="$TOTAL_TIMESTEPS" -v sps="$SPS_PER_GPU" -v margin="$SPEED_MARGIN" -v eval_hours="$EVAL_HOURS" \
        'BEGIN {hours = steps / (sps * margin * 3600) + eval_hours; printf "%d", (hours == int(hours)) ? hours : int(hours) + 1}')
    echo "HOURS=$HOURS: $TOTAL_TIMESTEPS steps at $SPS_PER_GPU x $SPEED_MARGIN SPS, plus $EVAL_HOURS h of eval"
fi
[ "$HOURS" -ge 1 ] 2>/dev/null && [ "$HOURS" -le "$MAX_JOB_HOURS" ] || {
    echo "HOURS must be 1-$MAX_JOB_HOURS (got '$HOURS'); a longer run resumes when submitted again" >&2; exit 2; }
if [ "$WANDB" = 1 ] && [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs api.wandb.ai ~/.netrc; then
    echo "WANDB=1 needs WANDB_API_KEY in the environment or a stored 'wandb login'" >&2; exit 2
fi
mkdir -p experiments/logs

job_count=0
for arm_spec in $ARMS; do
    arm=${arm_spec%%:*}
    critic_type=state_value
    [ "$arm_spec" = "$arm" ] || critic_type=${arm_spec#*:}
    case "$arm" in baseline | critic_only) ;; *) echo "step 2 arms are baseline and critic_only (got '$arm')" >&2; exit 2 ;; esac
    for seed in $SEEDS; do
        job_count=$((job_count + 1))
        echo "ARM=$arm CRITIC_TYPE=$critic_type SEED=$seed TOTAL_TIMESTEPS=$TOTAL_TIMESTEPS ($epoch_count epochs): 1 $NODE_TYPE GPU x $HOURS h"
        [ "$CONFIRM" = 1 ] || continue
        ARM=$arm CRITIC_TYPE=$critic_type SEED=$seed TOTAL_TIMESTEPS=$TOTAL_TIMESTEPS MAX_MINIBATCH=$max_minibatch WANDB=$WANDB RUN_TAG=$RUN_TAG \
            sbatch -A "$ACCOUNT" --gpus "$GPUS" --constraint "$NODE_TYPE" --mem "$memory" --time "$HOURS:00:00" \
            scripts/berzelius/risk-train.sh
    done
done
echo "$job_count jobs x 1 $NODE_TYPE GPU x $HOURS h = up to $((job_count * HOURS * gpu_hour_cost)) GPU-h"
echo "wandb: $([ "$WANDB" = 1 ] && echo on || echo off)  run tag: ${RUN_TAG:-none}"
[ "$CONFIRM" = 1 ] || echo "dry run: nothing submitted (CONFIRM=1 submits; check projinfo for the hours left first)"
