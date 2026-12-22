#!/bin/bash
# Fine-tuning runs from the pretrained policy (and two from-scratch runs), each followed by the disturbed eval that measures collisions.
# Run on the login node from the checkout root. Prints the jobs first and submits only with CONFIRM=1:
#   ARMS="penalty4 nearmiss003" bash scripts/berzelius/risk-finetune.sh              # dry run
#   ARMS="penalty4 nearmiss003" CONFIRM=1 bash scripts/berzelius/risk-finetune.sh    # submit
# Settings, from the environment:
#   ARMS (required)  limit050, limit083  crash penalty kept, shared limit 0.05, 0.083
#                    contact030, contact022, contact016  crash penalty kept, contact near-miss score, shared limit 0.030,
#                                  0.022, 0.016 (the limit-0.065 policies measure about 0.022 on this score)
#                    separate      no crash penalty, separate limits, crash lambda from 0.1, at most 1.0
#                    crash07       no crash penalty, separate limits, crash lambda from 0.7
#                    penalty2, penalty4, penalty8  no safety critic, collision and offroad penalties x2, x4, x8
#                    nearmiss003, nearmiss01       no safety critic, reward -0.03, -0.1 per second of near-miss score 1
#                    nearmiss_contact007           no safety critic, reward -0.07 per second of contact near-miss score 1
#                    penalty2_nearmiss_contact007  the same with collision and offroad penalties x2
#                    scratch_contact070, scratch_contact035  from a random policy, 4B steps, lambda from 0.01 and at most
#                                  0.2, contact near-miss score, shared limit 0.070, 0.035
#                    scratch_pid_floor  from a random policy, 4B steps, contact score, limit 0.030, PID lambda
#                                  (P 0.05, D 0.5) from and never below 0.05, at most 0.2; snapshots every 20 epochs
#                    scratch_pid_floor_fit05  the same, with the critic fit on half of each rollout's segments
#                    action_value  crash penalty kept, shared limit 0.065, action-value risk critic
#                    eval083       only the disturbed eval of the finished limit-0.083 run
#   SEEDS ("1")      e.g. "2 3"
#   WANDB (0)        1: log to wandb too; needs WANDB_API_KEY
#   ACCOUNT (berzelius-2026-211)
set -euo pipefail
ARMS=${ARMS:-}
SEEDS=${SEEDS:-1}
CONFIRM=${CONFIRM:-0}
ACCOUNT=${ACCOUNT:-berzelius-2026-211}
export WANDB=${WANDB:-0}
[ -n "$ARMS" ] || { echo "set ARMS (see the header)" >&2; exit 2; }
[ -f setup.py ] || { echo "run from the OpenGigaflow checkout root" >&2; exit 2; }

export TOTAL_TIMESTEPS=2000000000 MAX_MINIBATCH=131072 WARMUP_EPOCHS=60 EVAL=0
export PRETRAINED=weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt
lambda_args=(risk.lagrangian.lambda_initial=0.1 risk.lagrangian.lambda_learning_rate=0.05)
separate_args=("${lambda_args[@]}" risk.lagrangian.crash.enabled=true risk.lagrangian.crash.rate_limit=0.06
    risk.lagrangian.crash.lambda_learning_rate=0.05)
scratch_args=(risk.lagrangian.lambda_initial=0.01 risk.lagrangian.lambda_learning_rate=0.003
    risk.lagrangian.lambda_max=0.2 risk.latent_weight=10 risk.transient_cost=contact)
pid_floor_args=(risk.lagrangian.lambda_initial=0.05 risk.lagrangian.lambda_min=0.05
    risk.lagrangian.lambda_learning_rate=0.003 risk.lagrangian.lambda_max=0.2 risk.lagrangian.proportional_gain=0.05
    risk.lagrangian.derivative_gain=0.5 risk.lagrangian.gap_smoothing_alpha=0.3 risk.latent_weight=10
    risk.transient_cost=contact train.snapshot_interval=20)
disturbed_args=(eval.num_scenarios=1000 eval.output_subdir=disturbed_1000 env.dt=0.3 env.scenario_length=400
    env.partner_blindness_prob=0.05 env.partner_blindness_prob_min=0.05 env.partner_blindness_trigger_prob=1.0
    env.phantom_braking_prob=0.1 env.phantom_braking_trigger_prob=0.03 env.scripted_pedestrian_ratio=0.3
    env.pose_noise_xy_m=0.025 env.pose_noise_yaw_deg=0.25)

submit_eval() {
    local run_name=$1
    shift
    RUN_NAME=$run_name BENCHMARK=selfplay_fast sbatch -A "$ACCOUNT" --time 0:10:00 "$@" \
        scripts/berzelius/risk-eval.sh "${disturbed_args[@]}"
}

training_count=0
for arm in $ARMS; do
    risk_arm=fixed critic_type=state_value no_penalty=0 cost_limit="" time_limit=2:30:00 from_scratch=0
    case "$arm" in
        limit050) cost_limit=0.05 tag=2b_w10_l050 train_args=("${lambda_args[@]}" risk.latent_weight=10) ;;
        limit083) cost_limit=0.083 tag=2b_w10 train_args=("${lambda_args[@]}" risk.latent_weight=10) ;;
        contact030 | contact022 | contact016) cost_limit=0.${arm#contact} tag=2b_w10_$arm
            train_args=("${lambda_args[@]}" risk.latent_weight=10 risk.transient_cost=contact) ;;
        action_value) critic_type=action_value time_limit=4:00:00
            cost_limit=0.065 tag=2b_w10_l065 train_args=("${lambda_args[@]}" risk.latent_weight=10) ;;
        separate) no_penalty=1 cost_limit=0.058 tag=2b_separate
            train_args=("${separate_args[@]}" risk.lagrangian.crash.lambda_initial=0.1 risk.lagrangian.crash.lambda_max=1.0) ;;
        crash07) no_penalty=1 cost_limit=0.058 tag=2b_separate_crash07
            train_args=("${separate_args[@]}" risk.lagrangian.crash.lambda_initial=0.7 risk.lagrangian.crash.lambda_max=2.0) ;;
        penalty2 | penalty4 | penalty8) risk_arm=baseline time_limit=2:00:00 tag=2b_$arm train_args=("env.hazard_penalty_scale=${arm#penalty}") ;;
        nearmiss003) risk_arm=baseline time_limit=2:00:00 tag=2b_$arm train_args=(env.near_miss_penalty_per_second=0.03) ;;
        nearmiss01) risk_arm=baseline time_limit=2:00:00 tag=2b_$arm train_args=(env.near_miss_penalty_per_second=0.1) ;;
        nearmiss_contact007) risk_arm=baseline time_limit=2:00:00 tag=2b_$arm
            train_args=(env.near_miss_penalty_per_second=0.07 risk.transient_cost=contact) ;;
        penalty2_nearmiss_contact007) risk_arm=baseline time_limit=2:00:00 tag=2b_$arm
            train_args=(env.hazard_penalty_scale=2 env.near_miss_penalty_per_second=0.07 risk.transient_cost=contact) ;;
        scratch_contact070 | scratch_contact035) from_scratch=1 time_limit=5:30:00 tag=$arm
            cost_limit=0.${arm#scratch_contact} train_args=("${scratch_args[@]}") ;;
        scratch_pid_floor) from_scratch=1 time_limit=5:30:00 tag=contact030_pid_floor
            cost_limit=0.030 train_args=("${pid_floor_args[@]}") ;;
        scratch_pid_floor_fit05) from_scratch=1 time_limit=5:30:00 tag=contact030_pid_floor_fit05
            cost_limit=0.030 train_args=("${pid_floor_args[@]}" risk.fit_fraction=0.5) ;;
        eval083) ;;
        *) echo "unknown arm '$arm'" >&2; exit 2 ;;
    esac
    for seed in $SEEDS; do
        if [ "$arm" = eval083 ]; then
            run_name=risk_fixed_state_value_pretrained_2b_w10_s$seed
            echo "eval only: $run_name"
            [ "$CONFIRM" = 1 ] && submit_eval "$run_name"
            continue
        fi
        hazard_suffix=""
        [ "$no_penalty" = 0 ] || hazard_suffix=_nohazard
        run_name=risk_fixed_${critic_type}${hazard_suffix}_pretrained_${tag}_s$seed
        [ "$risk_arm" = fixed ] || run_name=risk_baseline_pretrained_${tag}_s$seed
        start_settings=()
        if [ "$from_scratch" = 1 ]; then
            run_name=risk_fixed_${critic_type}_${tag}_s$seed
            start_settings=(PRETRAINED= WARMUP_EPOCHS=0 TOTAL_TIMESTEPS=4000000000)
        fi
        [ ! -e "experiments/$run_name" ] || { echo "skipped, folder exists: $run_name"; continue; }
        training_count=$((training_count + 1))
        echo "train + eval: $run_name  limit ${cost_limit:-none}  ${train_args[*]}"
        [ "$CONFIRM" = 1 ] || continue
        train_job=$(env "${start_settings[@]}" ARM=$risk_arm RUN_NAME=$run_name CRITIC_TYPE=$critic_type COST_LIMIT=$cost_limit SEED=$seed \
            EXCLUDE_HAZARD_REWARDS=$no_penalty \
            sbatch --parsable -A "$ACCOUNT" --gpus 1 --constraint fat --mem 128G --time "$time_limit" \
            scripts/berzelius/risk-train.sh "${train_args[@]}")
        echo "training job: $train_job"
        submit_eval "$run_name" --dependency=afterok:"$train_job" --kill-on-invalid-dep=yes
    done
done
echo "$training_count training runs, about 4 GPU-h each (2 without a critic, 9 from scratch; action_value is untimed)"
[ "$CONFIRM" = 1 ] || echo "dry run: nothing submitted (CONFIRM=1 submits; check projinfo first)"
