#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH -J BSCCM_N172
#SBATCH -o logs/BSCCM_N172_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/jureca/env.sh
S=".agent-research/results/N172-unpaired-not-1-1-alignment-via-frozen-he/BSCCM_train_n172_unpaired_gw_cc.py"

echo "[$(date +%T)] Step 1: Extract frozen DinoBloom-L features"
srun --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --exact python3 -I "$S" --extract-ssl

echo "[$(date +%T)] Step 2: Run 3-donor LODO folds 0,1,2 in parallel"
for d in 0 1 2; do
  srun --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --exact python3 -I "$S" --run-lodo --donor "$d" &
done
wait

echo "[$(date +%T)] Step 3: Aggregate N172 results"
srun --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --exact python3 -I "$S" --aggregate
echo "[$(date +%T)] N172 DONE"
