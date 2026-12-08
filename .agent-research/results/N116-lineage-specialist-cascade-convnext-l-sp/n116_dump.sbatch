#!/bin/bash
# N116 step 1: in-sample predictions of n110_cnxl_plain_s0_<d> on its SOURCE training rows (train_preds.npz) for the lineage gate. Env: d.
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
R=/home/hpc/v181bb/v181bb10/BSCCM; D9=$(ls -d $R/.agent-research/results/N099-*); W=/hnvme/workspace/v181bb10-bsccm; cd $R
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"; export WANDB_MODE=disabled
CMD=$($PY -I $D9/n099_cmd.py $W/runs/n110_cnxl_plain_s0_$d $W/runs/n110_cnxl_plain_s0_$d)
$PY $CMD --dump-train-preds 1
