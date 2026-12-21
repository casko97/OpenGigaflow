#!/bin/bash
#SBATCH --job-name ogf_nuplan_city_bins
#SBATCH --partition berzelius-cpu
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --time 02:00:00
#SBATCH --output experiments/logs/nuplan_city_bins_%j.out
#SBATCH --error experiments/logs/nuplan_city_bins_%j.err
# Converts the four nuPlan city maps (map.gpkg) into the map-only bins the Val14 co-simulation reads (CITY_BIN_DIR,
# nuplan__<map>.bin): py123d (maps only: it is pointed at an empty log folder) then py123d_flow convert --map_only.
# Both tools run from a throwaway env on node-local disk; only the four bins reach the project folder.
# Cost: 16 cores for 2 h at most = 2 GPU-h. Needs internet on the node.
# Submit from the checkout root, once experiments/logs exists:
#   sbatch -A berzelius-2026-211 scripts/berzelius/nuplan-city-bins.sh
# Settings, from the environment:
#   COSIM_ROOT (/proj/rpl-soro/users/x_carsk/nuplan_cosim)  the bins go to $COSIM_ROOT/city_bins
#   NUPLAN_MAPS_ROOT (/proj/common-datasets/nuPlan/v1.1/maps)  holds nuplan-maps-v1.0.json and the city folders
#   PY123D_FLOW_REF (main)  py123d_flow git ref; py123d comes from its lock file. Both are written to city_bins/refs.txt
#   DEVKIT_REF (nuplan-devkit-v1.2)  nuplan-devkit tag, installed without its dependencies for py123d's nuPlan parser
set -eo pipefail
COSIM_ROOT=${COSIM_ROOT:-/proj/rpl-soro/users/x_carsk/nuplan_cosim}
NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-/proj/common-datasets/nuPlan/v1.1/maps}
PY123D_FLOW_REF=${PY123D_FLOW_REF:-main}
DEVKIT_REF=${DEVKIT_REF:-nuplan-devkit-v1.2}
CITY_MAP_NAMES=(us-ma-boston us-pa-pittsburgh-hazelwood us-nv-las-vegas-strip sg-one-north)

source scripts/slurm/job_env.sh || exit 1
set -u
module load Miniforge3/24.7.1-2-hpc1-bdist

WORK_DIR=/scratch/local/ogf_nuplan_city_bins_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}
TOOL_PREFIX=$WORK_DIR/tools
FLOW_DIR=$WORK_DIR/py123d_flow
ARROW_ROOT=$WORK_DIR/py123d_data
EMPTY_NUPLAN_ROOT=$WORK_DIR/no_logs
BIN_OUTPUT=$WORK_DIR/bins
CITY_BIN_DIR=$COSIM_ROOT/city_bins
export UV_CACHE_DIR=$WORK_DIR/uv_cache
export CONDA_PKGS_DIRS=$WORK_DIR/conda_pkgs
mkdir -p "$WORK_DIR" "$EMPTY_NUPLAN_ROOT/nuplan-v1.1/splits/trainval" "$BIN_OUTPUT"
[ -f "$NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json" ] || { echo "no nuplan-maps-v1.0.json in $NUPLAN_MAPS_ROOT"; exit 1; }
echo "START TIME: $(date)  work dir $WORK_DIR  maps $NUPLAN_MAPS_ROOT"

# NSC's mamba wrapper reads unset variables
set +u
mamba create -y -p "$TOOL_PREFIX" -c conda-forge python=3.11 uv
set -u
export PATH=$TOOL_PREFIX/bin:$PATH
git clone -q --branch "$PY123D_FLOW_REF" https://github.com/OpenGigaflow/py123d_flow.git "$FLOW_DIR"
cd "$FLOW_DIR"
uv sync --python "$TOOL_PREFIX/bin/python"
# py123d's nuplan extra; uv run --no-sync keeps uv from removing them again
uv pip install "SQLAlchemy==1.4.27" rasterio aioboto3 retry cachetools pytest
uv pip install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit.git@$DEVKIT_REF"

echo "== py123d: maps only"
# four maps need no ray cluster, whose workers here did not find the venv's packages
NUPLAN_DATA_ROOT=$EMPTY_NUPLAN_ROOT NUPLAN_MAPS_ROOT=$NUPLAN_MAPS_ROOT PY123D_DATA_ROOT=$ARROW_ROOT \
    uv run --no-sync py123d-conversion dataset=nuplan 'dataset.parser.splits=[nuplan_val]' execution=sequential_executor
ls -R "$ARROW_ROOT/maps" | head -20

echo "== py123d_flow: map-only bins"
uv run --no-sync convert --preset nuplan --map_only --py123d_path "$ARROW_ROOT" --output "$BIN_OUTPUT" \
    --workers "$SLURM_CPUS_PER_TASK"
ls -l "$BIN_OUTPUT"
[ -s "$BIN_OUTPUT/failures.jsonl" ] && { echo "== failures"; cat "$BIN_OUTPUT/failures.jsonl"; }
for map_name in "${CITY_MAP_NAMES[@]}"; do
    [ -f "$BIN_OUTPUT/nuplan__$map_name.bin" ] || { echo "missing nuplan__$map_name.bin (the planner looks for this name)"; exit 1; }
done

mkdir -p "$CITY_BIN_DIR"
for map_name in "${CITY_MAP_NAMES[@]}"; do
    cp "$BIN_OUTPUT/nuplan__$map_name.bin" "$CITY_BIN_DIR/"
done
{
    echo "py123d_flow $PY123D_FLOW_REF $(git -C "$FLOW_DIR" rev-parse HEAD)"
    echo "py123d $(uv run --no-sync python -c 'import importlib.metadata as m; print(m.version("py123d"))')"
    echo "maps $NUPLAN_MAPS_ROOT"
    echo "built by job ${SLURM_JOB_ID:-local} on $(date -I)"
} > "$CITY_BIN_DIR/refs.txt"
ls -lh "$CITY_BIN_DIR"
echo "END TIME: $(date)"
