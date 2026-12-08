#!/usr/bin/env bash
#SBATCH --job-name=BSCCM_N121
#SBATCH --partition=preempt_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 48
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/full/N121_%j.out

set -euo pipefail

# Forty-eight single-threaded CPU workers use a full NUMA fraction.
# Independent image chunks parallelize across cores and use memory-mapped inputs.
out=/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex
old=/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex
cd "$out"
export TMPDIR="/tmp/n121_full_${SLURM_JOB_ID}"
export XDG_CACHE_HOME="$TMPDIR/cache"
mkdir -p "$TMPDIR"

exec ~/.claude/skills/work-log/bin/preempt-run.sh -- /home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python -B n121_extract.py --all \
    --registration "$old/registration.csv" --calibration "$old/calibration_rows.npy" \
    --out "$out/full" --workers "${SLURM_CPUS_PER_TASK}"
