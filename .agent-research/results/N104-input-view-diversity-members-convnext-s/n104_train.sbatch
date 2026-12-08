#!/bin/bash
# N104 view member (ConvNeXt-S fine-tune with absent channels; 1 H100; train_lf resumes per epoch). Env: SRC (source run dir name), OUT, DROP.
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
R=/home/hpc/v181bb/v181bb10/BSCCM; D9=$(ls -d $R/.agent-research/results/N099-*); W=/hnvme/workspace/v181bb10-bsccm; cd $R
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"; export WANDB_MODE=offline WANDB_DIR=$W/wandb WANDB_PROJECT=BSCCM
CMD=$($PY -I $D9/n099_cmd.py $W/runs/$SRC $W/runs/$OUT drop_led=$DROP)
exec ~/.claude/skills/work-log/bin/preempt-run.sh -- $PY $CMD
