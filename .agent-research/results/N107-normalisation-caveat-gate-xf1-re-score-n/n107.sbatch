#!/bin/bash
# N107 eval-only dumps with source-only LED normalisation (1 GPU inference; ~5 min each).
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 01:30:00
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
W=/hnvme/workspace/v181bb10-bsccm; R=/home/hpc/v181bb/v181bb10/BSCCM; cd $R; export WANDB_MODE=disabled
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"
for spec in "b10 1" "b01 0"; do set -- $spec; d=$1; src=$2; C=$W/runs/n107_altnorm_n051_$d; mkdir -p $C
  [ -e $C/ckpt.pt ] || ln -s $W/runs/n051_v10_base_$d/ckpt.pt $C/ckpt.pt
  [ -f $C/features.npz ] && continue
  CMD=$($PY -I .agent-research/results/N098-lineage-classification-heads-for-larger/n098_dump_cmd.py $W/runs/n051_v10_base_$d | sed "s#--out $W/runs/n051_v10_base_$d#--out $C#")
  $PY .agent-research/results/N107-normalisation-caveat-gate-xf1-re-score-n/n107_dump.py .agent-research/results/N107-normalisation-caveat-gate-xf1-re-score-n/led_norm_src$src.npz -- $CMD
done
