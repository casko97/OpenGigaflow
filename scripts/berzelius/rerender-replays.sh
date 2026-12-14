#!/bin/bash
#SBATCH --job-name=ogf_rerender
#SBATCH --account=berzelius-2026-211
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=fat
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=ogf_rerender_%j.out
#SBATCH --error=ogf_rerender_%j.err
#
# Re-render existing interactive replay pages with the current viewer code.
# This does not evaluate a checkpoint or modify replay simulation data.
#
# Example:
#   RENDER_DIR=experiments/safety_q_critic_pilot_18664448/safety_critic_eval/selfplay_fast/safety_critic_18665906/rendered_replays sbatch scripts/berzelius/rerender-replays.sh
set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate opengigaflow.venv
module load buildenv-gcccuda/12.1.1-gcc12.3.0

set -u

render_dir=${RENDER_DIR:?Set RENDER_DIR to a rendered_replays directory}
[[ -d "$render_dir" ]] || { echo "Missing replay directory: $render_dir" >&2; exit 2; }

python - "$render_dir" <<'PY'
from pathlib import Path
import sys

from opengigaflow.viz import render_interactive_replay_zlib


replay_dir = Path(sys.argv[1])
pages = sorted(page for page in replay_dir.glob("*.html") if page.name != "index.html")
if not pages:
    raise SystemExit(f"No replay pages found in {replay_dir}")

for page in pages:
    replacement = page.with_suffix(".replacement.html")
    try:
        render_interactive_replay_zlib(page, replacement)
        replacement.replace(page)
    finally:
        replacement.unlink(missing_ok=True)
    print(f"Rendered {page}")
PY
