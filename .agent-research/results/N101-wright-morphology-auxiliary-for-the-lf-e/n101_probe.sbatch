#!/bin/bash
# N101 step 1 probe: ridge on frozen features (CPU, 48 cores; small dense solves).
#SBATCH --partition=preempt_cpu
#SBATCH -c 48
#SBATCH -t 01:00:00
#SBATCH -o /home/hpc/v181bb/v181bb10/BSCCM/logs/%x_%j.out
set -euo pipefail
D=$(ls -d /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N101-*); cd $D/codex
apptainer exec -B /hnvme,/home/hpc /hnvme/workspace/v181bb10-bsccm/env/bsccm.sif python3 -IB n101_probe.py --features /hnvme/workspace/v181bb10-bsccm/runs/n101_gs_features --out $D/probe
