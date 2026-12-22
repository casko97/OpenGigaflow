#!/bin/bash
# Full-budget runs from a random policy, one whole fat node (8 x A100 80 GB) each, as multi-gpu-load-profiling.sh on
# berzelius-setup runs it. Each run is a chain of 72 h jobs that resume from trainer_state.pt; a link that starts after
# the run finished exits at once. After the chain: the disturbed eval and selfplay_fast, each on one thin GPU.
# Run on the login node from the checkout root. Prints the jobs first and submits only with CONFIRM=1:
#   ARMS="default penalty critic" bash scripts/berzelius/risk-scratch-full.sh              # dry run
#   ARMS="default penalty critic" CONFIRM=1 bash scripts/berzelius/risk-scratch-full.sh    # submit
# Settings, from the environment:
#   ARMS (required)  default           risk off, the released recipe
#                    penalty           no critic; collision and offroad penalties x2 plus -0.07 per second of contact
#                                      near-miss score 1
#                    critic            crash penalty kept; state-value critic on the contact score, fit on half of each
#                                      rollout's segments, limit 0.030, PID lambda (P 0.05, D 0.5) from and never below
#                                      0.05, at most 0.2
#                    critic_nopenalty  the critic with the collision and offroad penalties out of the reward; lambda from
#                                      and never below 0.1, at most 0.5
#   SEEDS ("1")                 e.g. "1 2"
#   TOTAL_TIMESTEPS (1e12)      agent steps over all 8 GPUs
#   LINKS (2)                   72 h jobs per run
#   TEST (0)                    1: the node check instead: two 2 h links per run (the second resumes the first),
#                               no evals; run names end in _test
#   WANDB (0)                   1: log to wandb too; needs WANDB_API_KEY
#   ACCOUNT (berzelius-2026-211)
set -euo pipefail
ARMS=${ARMS:-}
SEEDS=${SEEDS:-1}
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-1000000000000}
LINKS=${LINKS:-2}
TEST=${TEST:-0}
CONFIRM=${CONFIRM:-0}
ACCOUNT=${ACCOUNT:-berzelius-2026-211}
export WANDB=${WANDB:-0}
[ -n "$ARMS" ] || { echo "set ARMS (see the header)" >&2; exit 2; }
[ -f setup.py ] || { echo "run from the OpenGigaflow checkout root" >&2; exit 2; }

NODE_GPU_COUNT=8
FAT_GPU_HOUR_COST=2
link_time=3-00:00:00
link_hours=72
if [ "$TEST" = 1 ]; then
    LINKS=2 link_time=2:00:00 link_hours=2
fi
# about 7450 epochs for 1e12 steps on 8 GPUs: a checkpoint every ~10 min, a snapshot every ~34B steps
export TOTAL_TIMESTEPS MAX_MINIBATCH=131072 CHECKPOINT_INTERVAL=25 EVAL=0 PRETRAINED= WARMUP_EPOCHS=0
snapshot_args=(train.snapshot_interval=250)
budget_label=$((TOTAL_TIMESTEPS / 1000000000))b
[ $((TOTAL_TIMESTEPS % 1000000000000)) != 0 ] || budget_label=$((TOTAL_TIMESTEPS / 1000000000000))t
critic_args=(risk.latent_weight=10 risk.transient_cost=contact risk.fit_fraction=0.5
    risk.lagrangian.lambda_learning_rate=0.003 risk.lagrangian.proportional_gain=0.05 risk.lagrangian.derivative_gain=0.5
    risk.lagrangian.gap_smoothing_alpha=0.3)
disturbed_args=(eval.num_scenarios=1000 eval.output_subdir=disturbed_1000 env.dt=0.3 env.scenario_length=400
    env.partner_blindness_prob=0.05 env.partner_blindness_prob_min=0.05 env.partner_blindness_trigger_prob=1.0
    env.phantom_braking_prob=0.1 env.phantom_braking_trigger_prob=0.03 env.scripted_pedestrian_ratio=0.3
    env.pose_noise_xy_m=0.025 env.pose_noise_yaw_deg=0.25)

run_count=0
for arm in $ARMS; do
    risk_arm=fixed no_penalty=0 cost_limit=0.030
    case "$arm" in
        default) risk_arm=baseline cost_limit="" train_args=() ;;
        penalty) risk_arm=baseline cost_limit=""
            train_args=(env.hazard_penalty_scale=2 env.near_miss_penalty_per_second=0.07 risk.transient_cost=contact) ;;
        critic) train_args=("${critic_args[@]}" risk.lagrangian.lambda_initial=0.05 risk.lagrangian.lambda_min=0.05
            risk.lagrangian.lambda_max=0.2) ;;
        critic_nopenalty) no_penalty=1
            train_args=("${critic_args[@]}" risk.lagrangian.lambda_initial=0.1 risk.lagrangian.lambda_min=0.1
                risk.lagrangian.lambda_max=0.5) ;;
        *) echo "unknown arm '$arm'" >&2; exit 2 ;;
    esac
    for seed in $SEEDS; do
        run_name=risk_full_${budget_label}_${arm}_s$seed
        [ "$TEST" = 0 ] || run_name=${run_name}_test
        [ ! -e "experiments/$run_name" ] || { echo "skipped, folder exists: $run_name"; continue; }
        run_count=$((run_count + 1))
        echo "$LINKS x $link_time on 8 fat GPUs: $run_name  limit ${cost_limit:-none}  ${train_args[*]}"
        [ "$CONFIRM" = 1 ] || continue
        dependency=()
        for _ in $(seq "$LINKS"); do
            link_job=$(ARM=$risk_arm RUN_NAME=$run_name COST_LIMIT=$cost_limit SEED=$seed EXCLUDE_HAZARD_REWARDS=$no_penalty \
                sbatch --parsable -A "$ACCOUNT" --job-name "ogf_$run_name" --nodes 1 --gpus "$NODE_GPU_COUNT" \
                --constraint fat --mem 0 --time "$link_time" "${dependency[@]}" \
                scripts/berzelius/risk-train.sh "${train_args[@]}" "${snapshot_args[@]}")
            echo "  training link: $link_job"
            dependency=(--dependency=afterany:"$link_job")
        done
        [ "$TEST" = 0 ] || continue
        RUN_NAME=$run_name BENCHMARK=selfplay_fast sbatch -A "$ACCOUNT" --time 0:10:00 \
            --dependency=afterok:"$link_job" --kill-on-invalid-dep=yes scripts/berzelius/risk-eval.sh "${disturbed_args[@]}"
        RUN_NAME=$run_name BENCHMARK=selfplay_fast sbatch -A "$ACCOUNT" \
            --dependency=afterok:"$link_job" --kill-on-invalid-dep=yes scripts/berzelius/risk-eval.sh
    done
done
max_gpu_hours=$((run_count * LINKS * link_hours * NODE_GPU_COUNT * FAT_GPU_HOUR_COST))
echo "$run_count runs; at most $max_gpu_hours GPU-h if every link used its full $link_time (a finished run's later links exit at once)"
[ "$CONFIRM" = 1 ] || echo "dry run: nothing submitted (CONFIRM=1 submits; check projinfo first)"
