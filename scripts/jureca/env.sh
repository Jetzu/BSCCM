# JURECA-DC environment for BSCCM. Source on the login node and at the top of every job:
#   source scripts/jureca/env.sh
# Override any variable by exporting it before sourcing (e.g. BSCCM_VENV for a different venv).
jutil env activate -p hai_1421 >/dev/null 2>&1
module --force purge >/dev/null 2>&1
module load Stages/2026 GCC Python >/dev/null 2>&1          # torch wheels ship their own CUDA 12.8 runtime
: "${BSCCM_PROJ:=/p/project1/hai_1421/$USER}"
: "${BSCCM_VENV:=$BSCCM_PROJ/venv}"
: "${BSCCM_WORK:=/p/scratch/hai_1421/bsccm}"                # packed data, models, runs (scratch: no backup, 90-day purge)
: "${BSCCM_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # this checkout (replaces /home/hpc/v181bb/v181bb10/BSCCM)
source "$BSCCM_VENV/bin/activate"
export BSCCM_PROJ BSCCM_VENV BSCCM_WORK BSCCM_REPO
export HF_HOME="${HF_HOME:-$BSCCM_PROJ/cache/hf}" TORCH_HOME="${TORCH_HOME:-$BSCCM_PROJ/cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BSCCM_PROJ/cache/pip}"
export WANDB_MODE=offline WANDB_DIR="${WANDB_DIR:-$BSCCM_WORK/wandb}" WANDB_PROJECT="${WANDB_PROJECT:-BSCCM}"
# Compute nodes have no internet: force offline hub access inside jobs.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
