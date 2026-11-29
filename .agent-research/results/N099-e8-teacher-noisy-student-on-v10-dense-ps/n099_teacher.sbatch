#!/bin/bash
# N099 step 1: train-row predictions of the 5 E8 panel models (both directions, --dump-train-preds; inference only) + E8 teacher.
# Placement: 1 GPU (CNN inference on ~130-270k cells per run). Idempotent.
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -uo pipefail
R=/home/hpc/v181bb/v181bb10/BSCCM; D=$(ls -d $R/.agent-research/results/N099-*); D8=$(ls -d $R/.agent-research/results/N098-*); W=/hnvme/workspace/v181bb10-bsccm; cd $R
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"; export WANDB_MODE=disabled
for r in n063_panel_s2 n063_panel_s3 n065_panel_z2 n065_panel_cyto n085_cnxs120_panel_s0; do for d in b10 b01; do run=$W/runs/${r}_$d
  [ -f $run/train_preds.npz ] && { echo "skip $run"; continue; }
  cmd=$($PY -I $D8/n098_dump_cmd.py $run | sed 's/--dump-features 1/--dump-train-preds 1/'); echo "RUN $cmd"; eval $PY $cmd || echo "DUMPFAIL $run"
done; done
$PY -I $D/n099_build_teacher.py
