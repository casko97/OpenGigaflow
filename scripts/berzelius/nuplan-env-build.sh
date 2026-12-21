#!/bin/bash
#SBATCH --job-name ogf_nuplan_env
#SBATCH --partition berzelius-cpu
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --time 02:00:00
#SBATCH --output experiments/logs/nuplan_env_build_%j.out
#SBATCH --error experiments/logs/nuplan_env_build_%j.err
# Builds the nuPlan Val14 co-simulation environment once (scripts/slurm/eval_nuplan.sh): clones nuplan-devkit and CaRL's
# nuPlan folder into $COSIM_ROOT, builds CaRL's carl_nuplan conda env on node-local disk with CPU-only torch (the planner
# runs on CPU), checks that this checkout's planner imports in it, and conda-packs it into one file, so the env adds no
# files to the nearly full project file quota. Cost: 16 cores for 2 h at most = 2 GPU-h. Needs internet on the node.
# Submit from the checkout root, once experiments/logs exists:
#   sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-env-build.sh
# Settings, from the environment:
#   COSIM_ROOT (/proj/rpl-soro/users/x_carsk/nuplan_cosim)  repos, packed env and results of the co-simulation
#   DEVKIT_REF (nuplan-devkit-v1.2)  nuplan-devkit git tag, as CaRL's README uses
#   CARL_REF (main)                  CaRL git ref; the commit used is written next to the packed env
# Result: $COSIM_ROOT/envs/carl_nuplan.tar.gz (+ .freeze.txt, .refs.txt). An eval job unpacks it with
#   mkdir -p /scratch/local/carl_nuplan && tar -xzf $COSIM_ROOT/envs/carl_nuplan.tar.gz -C /scratch/local/carl_nuplan
#   source /scratch/local/carl_nuplan/bin/activate && conda-unpack
# and puts the clones on PYTHONPATH (eval_nuplan.sh does), since editable installs cannot be packed.
set -eo pipefail
COSIM_ROOT=${COSIM_ROOT:-/proj/rpl-soro/users/x_carsk/nuplan_cosim}
DEVKIT_REF=${DEVKIT_REF:-nuplan-devkit-v1.2}
CARL_REF=${CARL_REF:-main}
TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu

source scripts/slurm/job_env.sh || exit 1
set -u
module load Miniforge3/24.7.1-2-hpc1-bdist
module load buildenv-gcccuda/12.1.1-gcc12.3.0

WORK_DIR=/scratch/local/ogf_nuplan_env_${SLURM_JOB_ID:-local}
ENV_PREFIX=$WORK_DIR/carl_nuplan
PACKER_PREFIX=$WORK_DIR/packer
DEVKIT_DIR=$COSIM_ROOT/nuplan-devkit
CARL_DIR=$COSIM_ROOT/CaRL
PACKED_ENV=$COSIM_ROOT/envs/carl_nuplan.tar.gz
export CONDA_PKGS_DIRS=$WORK_DIR/conda_pkgs
mkdir -p "$WORK_DIR" "$COSIM_ROOT/envs"
echo "START TIME: $(date)  work dir $WORK_DIR  cosim root $COSIM_ROOT"

if [ ! -d "$DEVKIT_DIR/.git" ]; then
    git clone -q --depth 1 --branch "$DEVKIT_REF" https://github.com/motional/nuplan-devkit.git "$DEVKIT_DIR"
fi
if [ ! -d "$CARL_DIR/.git" ]; then
    git clone -q --depth 1 --branch "$CARL_REF" --filter=blob:none --sparse https://github.com/autonomousvision/CaRL.git "$CARL_DIR"
    git -C "$CARL_DIR" sparse-checkout set nuPlan
fi

PIP="$ENV_PREFIX/bin/python -m pip"
# a rerun in the same allocation reuses the env of a run that failed after its installs
if [ ! -f "$WORK_DIR/installs_done" ]; then
    # NSC's mamba wrapper reads unset variables
    set +u
    mamba create -y -p "$ENV_PREFIX" -c conda-forge python=3.9 pip=25.1.1
    mamba create -y -p "$PACKER_PREFIX" -c conda-forge conda-pack
    set -u
    $PIP install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url "$TORCH_CPU_INDEX"
    $PIP install -r "$CARL_DIR/nuPlan/requirements_nuplan.txt"
    # the clone replaces the PyPI devkit and the CPU wheels above replace the default CUDA torch
    grep -v -E '^(nuplan-devkit|torch|torchvision|torchaudio)==' "$CARL_DIR/nuPlan/requirements_carl.txt" > "$WORK_DIR/requirements_carl_rest.txt"
    $PIP install -r "$WORK_DIR/requirements_carl_rest.txt"
    touch "$WORK_DIR/installs_done"
fi
# CaRL pins setuptools 59.5.0, which pip writes over conda's copy: drop conda's record so pip owns all of it
if compgen -G "$ENV_PREFIX/conda-meta/setuptools-*.json" > /dev/null; then
    set +u
    mamba remove -y -p "$ENV_PREFIX" --force setuptools
    set -u
    $PIP install --force-reinstall --no-deps setuptools==59.5.0
fi

echo "== planner import check against a throwaway copy of this checkout"
CHECK_COPY=$WORK_DIR/opengigaflow_check
rsync -a --exclude .git --exclude experiments --exclude weights --exclude '*.so' --exclude '*venv*' "$PD/" "$CHECK_COPY/"
(cd "$CHECK_COPY" && NO_TRAIN=1 "$ENV_PREFIX/bin/python" setup.py build_ext --inplace --force > "$WORK_DIR/build_ext.log" 2>&1) \
    || { tail -40 "$WORK_DIR/build_ext.log"; echo "binding build failed"; exit 1; }
# python -c puts the working directory first: run it in the copy, not in the checkout without a 3.9 binding
cd "$CHECK_COPY"
PYTHONPATH=$CHECK_COPY:$CARL_DIR/nuPlan:$DEVKIT_DIR "$ENV_PREFIX/bin/python" -c "
import torch, nuplan, carl_nuplan
import opengigaflow.ocean.cosim.nuplan.planner as planner
from nuplan.planning.script import run_simulation
print('imports ok: torch', torch.__version__, 'cuda', torch.version.cuda, '| planner', planner.__file__)"

$PIP freeze > "$PACKED_ENV.freeze.txt.tmp"
{
    echo "nuplan-devkit $DEVKIT_REF $(git -C "$DEVKIT_DIR" rev-parse HEAD)"
    echo "CaRL $CARL_REF $(git -C "$CARL_DIR" rev-parse HEAD)"
    echo "built by job ${SLURM_JOB_ID:-local} on $(date -I) from OpenGigaflow $(git -C "$PD" rev-parse --short HEAD)"
} > "$PACKED_ENV.refs.txt.tmp"
"$PACKER_PREFIX/bin/conda-pack" -p "$ENV_PREFIX" -o "$PACKED_ENV.tmp" --format tar.gz --n-threads "$SLURM_CPUS_PER_TASK"
echo "== the packed env, unpacked, builds the binding and imports the planner"
UNPACK_CHECK=$WORK_DIR/unpack_check
rm -rf "$UNPACK_CHECK" && mkdir -p "$UNPACK_CHECK"
tar -xzf "$PACKED_ENV.tmp" -C "$UNPACK_CHECK"
"$UNPACK_CHECK/bin/python" "$UNPACK_CHECK/bin/conda-unpack"
NO_TRAIN=1 "$UNPACK_CHECK/bin/python" setup.py build_ext --inplace --force > "$WORK_DIR/build_ext_unpacked.log" 2>&1 \
    || { tail -40 "$WORK_DIR/build_ext_unpacked.log"; echo "binding build in the unpacked env failed"; exit 1; }
PYTHONPATH=$CHECK_COPY:$CARL_DIR/nuPlan:$DEVKIT_DIR "$UNPACK_CHECK/bin/python" -c "
import opengigaflow.ocean.cosim.nuplan.planner as planner
print('unpacked env ok |', planner.__file__)"
mv "$PACKED_ENV.tmp" "$PACKED_ENV"
mv "$PACKED_ENV.freeze.txt.tmp" "$PACKED_ENV.freeze.txt"
mv "$PACKED_ENV.refs.txt.tmp" "$PACKED_ENV.refs.txt"
ls -lh "$PACKED_ENV"
echo "files under $COSIM_ROOT: $(find "$COSIM_ROOT" | wc -l)"
echo "END TIME: $(date)"
