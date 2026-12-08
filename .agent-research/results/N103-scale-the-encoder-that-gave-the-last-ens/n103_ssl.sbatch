#!/bin/bash
# N103 ConvNeXt-B in-domain SSL (1 H100; resumes from ckpt.pt; SIGTERM-safe). Env: EX (0|1 = excluded/test draw).
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 20:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
W=/hnvme/workspace/v181bb10-bsccm; cd /home/hpc/v181bb/v181bb10/BSCCM
export WANDB_MODE=offline WANDB_DIR=$W/wandb WANDB_PROJECT=BSCCM
exec ~/.claude/skills/work-log/bin/preempt-run.sh -- apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3 scripts/train_ssl_lf.py --arm aug --out $W/runs/n103_ssl_cnxb_200_ex$EX --arch convnext_base --epochs 200 --bs 512 --views 2 --lr 0.002 --lam 0.05 --proj-dim 256 --rows all --exclude-batch $EX --seed 0 --workers 15
