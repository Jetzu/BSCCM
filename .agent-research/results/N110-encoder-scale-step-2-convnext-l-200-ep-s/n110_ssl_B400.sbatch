#!/bin/bash
# N110 ConvNeXt-B SSL continued 200 -> 400 epochs from the N103 weights (1 GPU; resumes from ckpt.pt; SIGTERM-safe). Env: EX (0|1 = excluded/test draw).
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 20:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
W=/hnvme/workspace/v181bb10-bsccm; cd /home/hpc/v181bb/v181bb10/BSCCM
export WANDB_MODE=offline WANDB_DIR=$W/wandb WANDB_PROJECT=BSCCM
exec ~/.claude/skills/work-log/bin/preempt-run.sh -- apptainer exec --nv -B /hnvme,/home/hpc $W/env/bsccm.sif python3 scripts/train_ssl_lf.py --arm aug --out $W/runs/n110_ssl_cnxb_400_ex$EX --init-from $W/runs/n103_ssl_cnxb_200_ex$EX/ckpt.pt --arch convnext_base --epochs 200 --bs 512 --views 2 --lr 0.002 --lam 0.05 --proj-dim 256 --rows all --exclude-batch $EX --seed 1000 --workers 15
