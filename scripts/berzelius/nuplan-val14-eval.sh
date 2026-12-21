#!/bin/bash
#SBATCH --job-name ogf_nuplan_val14
#SBATCH --partition berzelius-cpu
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 128
#SBATCH --time 1-00:00:00
#SBATCH --output experiments/logs/nuplan_val14_%j.out
#SBATCH --error experiments/logs/nuplan_val14_%j.err
# nuPlan Val14 closed-loop eval of one run on Berzelius: unpacks the env of nuplan-env-build.sh to node-local disk, points
# scripts/slurm/eval_nuplan.sh at the common nuPlan copy and the bins of nuplan-city-bins.sh, and runs both challenges
# (reactive IDM agents, then non-reactive log replay). The planner runs on CPU, so a CPU node suits it: a whole node is
# 128 cores = 8 GPU-h per hour. Results: $RUN_DIR/eval/nuplan_val14[_nonreactive]_<date>_<job>.
# Submit from the checkout root, once experiments/logs exists:
#   RUN_DIR=experiments/<run> sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-val14-eval.sh
# Settings, from the environment:
#   RUN_DIR (required)       the run folder holding final_model.pt and config.yaml
#   CHALLENGES (both)        closed_loop_reactive_agents_opengigaflow and/or closed_loop_nonreactive_agents_opengigaflow
#   COSIM_ROOT (/proj/rpl-soro/users/x_carsk/nuplan_cosim)  packed env, clones, city bins, a writable copy of the maps
#                            (maps/, made on first use) and NUPLAN_EXP_ROOT (exp/)
#   NUPLAN_ROOT (/proj/common-datasets/nuPlan/v1.1)         holds maps/ (copied) and splits/val/ (read in place)
#   WORKER, THREADS_PER_NODE, LIMIT_TOTAL_SCENARIOS, COSIM_OBS_HTML, EVAL_TAG  passed on to eval_nuplan.sh and the runner
#   (smoke test: WORKER=sequential LIMIT_TOTAL_SCENARIOS=10 EVAL_TAG=_smoke)
set -eo pipefail
RUN_DIR=${RUN_DIR:-}
[ -n "$RUN_DIR" ] || { echo "set RUN_DIR to a run folder holding final_model.pt" >&2; exit 2; }
CHALLENGES_TO_RUN=${CHALLENGES:-"closed_loop_reactive_agents_opengigaflow closed_loop_nonreactive_agents_opengigaflow"}
COSIM_ROOT=${COSIM_ROOT:-/proj/rpl-soro/users/x_carsk/nuplan_cosim}
NUPLAN_ROOT=${NUPLAN_ROOT:-/proj/common-datasets/nuPlan/v1.1}

source scripts/slurm/job_env.sh || exit 1
set -u
module load buildenv-gcccuda/12.1.1-gcc12.3.0

ENV_DIR=/scratch/local/carl_nuplan_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}
if [ ! -x "$ENV_DIR/bin/python" ]; then
    mkdir -p "$ENV_DIR"
    tar -xzf "$COSIM_ROOT/envs/carl_nuplan.tar.gz" -C "$ENV_DIR"
    "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
fi

export RUN_DIR
export PY=$ENV_DIR/bin/python
export NUPLAN_DEVKIT_ROOT=$COSIM_ROOT/nuplan-devkit
export CARL_DEVKIT_ROOT=$COSIM_ROOT/CaRL/nuPlan
export CITY_BIN_DIR=$COSIM_ROOT/city_bins
export NUPLAN_EXP_ROOT=$COSIM_ROOT/exp
export NUPLAN_DATA_ROOT=$NUPLAN_ROOT
# nuplan-devkit writes lock files and layer caches into the maps folder, and the common copy is read-only
export NUPLAN_MAPS_ROOT=$COSIM_ROOT/maps
if [ ! -f "$NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json" ]; then
    rsync -a "$NUPLAN_ROOT/maps/" "$NUPLAN_MAPS_ROOT/"
fi
# the common copy keeps the val logs in splits/val, not in the runner's default nuplan-v1.1/splits/val
export NUPLAN_VAL_DB_DIR=$NUPLAN_ROOT/splits/val
export WANDB_REPORT=0
mkdir -p "$NUPLAN_EXP_ROOT"
echo "START TIME: $(date)  run $RUN_DIR  env $ENV_DIR  challenges: $CHALLENGES_TO_RUN"

challenge_failures=0
for challenge in $CHALLENGES_TO_RUN; do
    echo "== $challenge"
    CHALLENGES=$challenge bash scripts/slurm/eval_nuplan.sh || challenge_failures=$((challenge_failures + 1))
done
echo "END TIME: $(date)  failed challenges: $challenge_failures"
exit $((challenge_failures > 0))
