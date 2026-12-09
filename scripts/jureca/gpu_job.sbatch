#!/bin/bash
# One dc-hwai node (4x H100, billed as a whole node). Runs up to 4 single-GPU python commands side by side.
#   CMDS=jobs.txt sbatch scripts/jureca/gpu_job.sbatch     # one "script.py args" per line, max 4 lines
#   CMD="scripts/train_lf.py ..." sbatch scripts/jureca/gpu_job.sbatch   # a single command (3 GPUs idle!)
# Trainers resume from <out>/ckpt.pt, so a resubmit continues an unfinished run.
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16          # dc-hwai: 64 cores (128 threads) per node; cpus-per-task counts cores
#SBATCH --time=08:00:00
#SBATCH -J bsccm_gpu
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"            # submit from the repository root
source scripts/jureca/env.sh
mkdir -p "$WANDB_DIR"
if [[ -n "${CMDS:-}" ]]; then mapfile -t LINES < <(grep -v '^\s*\(#\|$\)' "$CMDS"); else LINES=("$CMD"); fi
(( ${#LINES[@]} <= 4 )) || { echo "max 4 commands per node, got ${#LINES[@]}" >&2; exit 2; }
for line in "${LINES[@]}"; do
  echo "[$(date +%T)] start: $line"
  srun --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --exact bash -c "python3 -I $line" &
done
wait
