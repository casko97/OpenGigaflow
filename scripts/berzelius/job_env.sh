# Environment of the scripts/berzelius jobs, sourced after the #SBATCH block by a job submitted from the checkout root:
#   source scripts/berzelius/job_env.sh || exit 1
# Loads the Berzelius modules and the opengigaflow.venv mamba env, rebuilds the C extension when its sources changed,
# and defines start_gpu_monitor <dir>. Also sets everything scripts/slurm/job_env.sh sets (PD, SLURM_CPUS_PER_TASK, ...).
source scripts/slurm/job_env.sh || return 1
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0
bash "$PD/scripts/slurm/build_ext_if_changed.sh" "$PD" || return 1
GPU_COUNT=${SLURM_GPUS_ON_NODE:-$(nvidia-smi --list-gpus | wc -l)}
echo "gpus: $GPU_COUNT  python: $(command -v python)"

# nvidia-smi samples every 5 s into <dir>/gpu_usage.csv until the job ends
start_gpu_monitor() {
    mkdir -p "$1"
    nvidia-smi \
        --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
        --format=csv --loop=5 >> "$1/gpu_usage.csv" &
    GPU_MONITOR_PID=$!
    trap 'kill "$GPU_MONITOR_PID" 2>/dev/null || true' EXIT
}
