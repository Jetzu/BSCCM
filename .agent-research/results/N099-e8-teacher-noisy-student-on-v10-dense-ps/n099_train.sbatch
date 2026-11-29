#!/bin/bash
# N099 student/arm training (ResNet-50 fine-tune, 1 GPU; train_lf.py resumes from ckpt.pt each epoch). Env: DIR (b10|b01).
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
R=/home/hpc/v181bb/v181bb10/BSCCM; D9=$(ls -d $R/.agent-research/results/N099-*); W=/hnvme/workspace/v181bb10-bsccm; cd $R
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"; export WANDB_MODE=offline WANDB_DIR=$W/wandb WANDB_PROJECT=BSCCM
CMD=$($PY -I $D9/n099_cmd.py $W/runs/n051_v10_base_$DIR $W/runs/n099_student_$DIR pseudo=$W/runs/n099/teacher_$DIR.npz pseudo_w=0.3)
exec ~/.claude/skills/work-log/bin/preempt-run.sh -- $PY $CMD
