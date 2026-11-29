#!/bin/bash
# N101 step 2: ResNet-50 fine-tune with the Wright-morphology auxiliary head (1 GPU; train_lf.py resumes per epoch). Env: DIR, PROTO.
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 05:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
R=/home/hpc/v181bb/v181bb10/BSCCM; D9=$(ls -d $R/.agent-research/results/N099-*); S=$(ls -d $R/.agent-research/results/N101-*)/codex/step2
W=/hnvme/workspace/v181bb10-bsccm; cd $R
PY="apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3"; export WANDB_MODE=offline WANDB_DIR=$W/wandb WANDB_PROJECT=BSCCM
CMD=$($PY -I $D9/n099_cmd.py $W/runs/n051_v10_base_$DIR $W/runs/n101_morph_$DIR morph_aux=$S/aux_$PROTO.npz morph_w=0.5)
exec ~/.claude/skills/work-log/bin/preempt-run.sh -- $PY $CMD
