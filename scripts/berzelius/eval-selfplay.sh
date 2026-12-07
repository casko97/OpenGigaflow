#!/bin/bash
#SBATCH --job-name=ogf_eval_selfplay
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=ogf_eval_selfplay_%j.out
#SBATCH --error=ogf_eval_selfplay_%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0
set -u

workers_per_gpu=${WORKERS_PER_GPU:-60}
render_filter=${RENDER_FILTER:-all_infractions}

if [[ -n "${MODEL_PATH:-}" ]]; then
    model_path="$MODEL_PATH"
    run_dir=$(dirname "$model_path")
    output_name=${EVAL_OUTPUT_NAME:-$(basename "$run_dir")}
else
    if [[ -z "${RUN_NAME:-}" || "${RUN_NAME}" == */* || "${RUN_NAME}" == . || "${RUN_NAME}" == .. ]]; then
        echo "Set RUN_NAME or MODEL_PATH, for example: RUN_NAME=baseline sbatch $0" >&2
        exit 2
    fi
    run_dir="experiments/${RUN_NAME}"
    model_path="${run_dir}/final_model.pt"
    output_name="$RUN_NAME"
fi

[[ -f "$model_path" ]] || { echo "Missing evaluation checkpoint: $model_path" >&2; exit 1; }
[[ "$workers_per_gpu" =~ ^[1-9][0-9]*$ ]] || { echo "WORKERS_PER_GPU must be a positive integer" >&2; exit 2; }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# parallel_eval creates eight --exact srun steps. Berzelius assigns each step a
# non-contiguous CPU mask; inherited core binding cannot be satisfied for it.
export SLURM_CPU_BIND=none

bash scripts/slurm/build_ext_if_changed.sh "$PWD"

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=5 > "${run_dir}/eval_gpu_usage_${SLURM_JOB_ID}.csv" &
gpu_monitor_pid=$!
trap 'kill "$gpu_monitor_pid" 2>/dev/null || true' EXIT

# One srun shard per GPU. The selfplay benchmark's configured 80,000 scenarios are split deterministically.
python scripts/parallel_eval.py selfplay \
    --num-nodes="$SLURM_JOB_NUM_NODES" \
    --shards-per-node=8 \
    vec.num_envs="$workers_per_gpu" \
    eval.render_filter="$render_filter" \
    eval.output_name="$output_name" \
    load_model_path="$model_path"
