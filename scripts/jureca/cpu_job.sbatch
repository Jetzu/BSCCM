#!/bin/bash
# CPU analysis job. hai_1421 can only use dc-hwai, so this still bills a full GPU node (64 core-h per hour):
# keep it short, or run light work on the login node.
#   CMD="scripts/score_goal_arms.py out control=..." sbatch scripts/jureca/cpu_job.sbatch
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64          # dc-hwai: max 64 (cores; = all 128 hardware threads)
#SBATCH --time=02:00:00
#SBATCH -J bsccm_cpu
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/jureca/env.sh
python3 -I $CMD
