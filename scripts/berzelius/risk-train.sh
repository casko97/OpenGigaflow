#!/bin/bash
#SBATCH --job-name ogf_risk_train
#SBATCH --nodes 1
#SBATCH --gpus 4
#SBATCH --constraint thin
#SBATCH --time 12:00:00
#SBATCH --output experiments/logs/risk_train_%j.out
#SBATCH --error experiments/logs/risk_train_%j.err
# One risk-plan training run (steps 2 and 3), one torchrun rank per GPU, then the selfplay_fast eval of its final model.
# Default allocation: 4 thin GPUs x 12 h = 48 GPU-h at most; change it on the sbatch line (--gpus, --time).
# Submit from the checkout root, once experiments/logs exists:
#   ARM=critic_only SEED=1 sbatch -A berzelius-2026-211 scripts/berzelius/risk-train.sh [hydra overrides...]
# Submitting the same RUN_NAME again resumes the run from its trainer_state.pt (e.g. after the wall time ran out);
# once the run has its final_model.pt, a submission exits at once.
# Settings, from the environment:
#   ARM (required)       baseline     risk off: the PPO reference
#                        critic_only  risk critic trained alongside, lambda off: the policy is unchanged (step 2)
#                        fixed        lambda against risk.lagrangian.cost_limit=COST_LIMIT (step 3)
#                        ewma         lambda against a tightened moving average of the measured risk (step 3)
#                        ewaf         lambda against Dual-SAC's expert-weighted threshold, which locks under a large
#                                     lambda; both start at COST_LIMIT (step 3)
#   CRITIC_TYPE (state_value)  state_value | action_value
#   COST_LIMIT           required by fixed, ewma and ewaf: pick it from step 2's losses/risk_estimate
#   EXCLUDE_HAZARD_REWARDS (0)  1: collision/offroad penalties reach the actor only as risk (lambda arms only)
#   SEED (1)             train.seed and vec.seed
#   TOTAL_TIMESTEPS (2000000000)  agent steps over all ranks; equal across arms so the runs compare
#   RUN_TAG              optional label in the default RUN_NAME, so a rerun starts fresh instead of resuming
#   RUN_NAME             default risk_<arm>[_<critic>][_nohazard][_pretrained][_<tag>]_s<seed>
#   PRETRAINED           policy weights to start from instead of a random policy, e.g.
#                        weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt; adds _pretrained to the RUN_NAME
#   WARMUP_EPOCHS (0; 30 with PRETRAINED)  first epochs that train only the value network and the risk critic
#   LEARNING_RATE        policy and value learning rate; default 0.0001 with PRETRAINED, else the config's
#   MAX_MINIBATCH (65536)  accumulation microbatch for 40 GB GPUs; 131072 on fat nodes
#   CHECKPOINT_INTERVAL (5)  epochs between trainer_state.pt saves, what a resubmission resumes from
#   EVAL (1)             0: skip the selfplay_fast eval after training
#   WANDB (0)            1: log to wandb as well as tensorboard; needs WANDB_API_KEY (sbatch passes the
#                        submitting shell's environment on) or a stored `wandb login`
set -eo pipefail
ARM=${ARM:-}
CRITIC_TYPE=${CRITIC_TYPE:-state_value}
COST_LIMIT=${COST_LIMIT:-}
EXCLUDE_HAZARD_REWARDS=${EXCLUDE_HAZARD_REWARDS:-0}
SEED=${SEED:-1}
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-2000000000}
MAX_MINIBATCH=${MAX_MINIBATCH:-65536}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-5}
EVAL=${EVAL:-1}
WANDB=${WANDB:-0}

risk_overrides=()
run_suffix=""
case "$ARM" in
    baseline) risk_overrides=(risk.enabled=false) ;;
    critic_only) risk_overrides=(risk.enabled=true "risk.critic_type=$CRITIC_TYPE") ;;
    fixed | ewma | ewaf)
        [ -n "$COST_LIMIT" ] || { echo "ARM=$ARM needs COST_LIMIT (from step 2's losses/risk_estimate)" >&2; exit 2; }
        risk_overrides=(risk.enabled=true "risk.critic_type=$CRITIC_TYPE" risk.lagrangian.enabled=true
            "risk.lagrangian.threshold_mode=$ARM" "risk.lagrangian.cost_limit=$COST_LIMIT")
        ;;
    *) echo "ARM must be baseline, critic_only, fixed, ewma or ewaf (got '$ARM')" >&2; exit 2 ;;
esac
[ "$ARM" = baseline ] || run_suffix="_${CRITIC_TYPE}"
if [ "$EXCLUDE_HAZARD_REWARDS" = 1 ]; then
    case "$ARM" in fixed | ewma | ewaf) ;; *) echo "EXCLUDE_HAZARD_REWARDS=1 needs ARM=fixed, ewma or ewaf" >&2; exit 2 ;; esac
    risk_overrides+=(risk.exclude_hazard_rewards=true)
    run_suffix="${run_suffix}_nohazard"
fi
PRETRAINED=${PRETRAINED:-}
LEARNING_RATE=${LEARNING_RATE:-}
start_overrides=()
if [ -n "$PRETRAINED" ]; then
    [ -f "$PRETRAINED" ] || { echo "PRETRAINED=$PRETRAINED does not exist" >&2; exit 2; }
    start_overrides=("train.initial_policy_path=$PRETRAINED")
    WARMUP_EPOCHS=${WARMUP_EPOCHS:-30}
    LEARNING_RATE=${LEARNING_RATE:-0.0001}
    run_suffix="${run_suffix}_pretrained"
fi
start_overrides+=("train.policy_warmup_epochs=${WARMUP_EPOCHS:-0}")
[ -z "$LEARNING_RATE" ] || start_overrides+=("train.learning_rate=$LEARNING_RATE")
RUN_TAG=${RUN_TAG:-}
RUN_NAME=${RUN_NAME:-risk_${ARM}${run_suffix}${RUN_TAG:+_$RUN_TAG}_s${SEED}}
if [ "$WANDB" = 1 ] && [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs api.wandb.ai ~/.netrc; then
    echo "WANDB=1 needs WANDB_API_KEY in the environment or a stored 'wandb login'" >&2; exit 2
fi

source scripts/berzelius/job_env.sh || exit 1
set -u
RUN_DIR=$PD/experiments/$RUN_NAME
if [ -f "$RUN_DIR/final_model.pt" ]; then
    echo "$RUN_NAME already finished ($RUN_DIR/final_model.pt exists): nothing to do"
    exit 0
fi
echo "START TIME: $(date)  run $RUN_NAME -> $RUN_DIR  ranks $GPU_COUNT  risk: ${risk_overrides[*]}  start: ${start_overrides[*]}"
start_gpu_monitor "$RUN_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
start=$(date +%s)

torchrun --standalone --nnodes=1 --nproc-per-node="$GPU_COUNT" --max_restarts=0 \
    -m opengigaflow.rl train \
    train.data_dir="$RUN_DIR" \
    run_name="$RUN_NAME" \
    tb=true \
    wandb="$([ "$WANDB" = 1 ] && echo true || echo false)" \
    train.seed="$SEED" \
    vec.seed="$SEED" \
    train.total_timesteps="$TOTAL_TIMESTEPS" \
    train.max_minibatch_size="$MAX_MINIBATCH" \
    train.checkpoint_interval="$CHECKPOINT_INTERVAL" \
    "${risk_overrides[@]}" \
    "${start_overrides[@]}" \
    "$@"
echo "training ended after $(($(date +%s) - start)) s"

if [ "$EVAL" = 1 ] && [ -f "$RUN_DIR/final_model.pt" ]; then
    echo "== selfplay_fast eval of $RUN_DIR/final_model.pt"
    python -m opengigaflow.rl eval selfplay_fast \
        load_model_path="$RUN_DIR/final_model.pt" \
        vec.num_envs="$SLURM_CPUS_PER_TASK" \
        eval.output_name="$RUN_NAME"
fi
echo "END TIME: $(date)"
