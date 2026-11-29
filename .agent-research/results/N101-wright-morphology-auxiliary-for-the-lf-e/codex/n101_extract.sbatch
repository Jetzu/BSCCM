#!/bin/bash
#SBATCH --job-name=bsccm_N101
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex/%x_%j.out
set -euo pipefail
work=/hnvme/workspace/v181bb10-bsccm
src=/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex
export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_OPENBLAS_NUM_THREADS=1
echo "1 GPU for batched ResNet-50 inference; 16 host CPUs for parallel raw-LF reads. Budget 0.5 GPU-h."
exec apptainer exec --nv -B /hnvme,/home/hpc "$work/env/bsccm.sif" python3 -IB \
    "$src/n101_extract.py" --out "${N101_FEATURE_DIR:-$work/runs/n101_gs_features}"
