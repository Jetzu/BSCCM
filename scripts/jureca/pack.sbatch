#!/bin/bash
# BSCCM zarr-zip -> fixed-record .npy pack (resumable; resubmit if it hits the time limit).
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64          # dc-hwai: max 64 (cores; = all 128 hardware threads)
#SBATCH --time=02:00:00
#SBATCH -J bsccm_pack
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/jureca/env.sh
W=$BSCCM_WORK
python3 -I scripts/pack.py $W/BSCCM.zarr.zip $W/bsccm_zip_index.npz $W/bsccm_zip_index_zarrmeta.json $W/pack ${SLURM_CPUS_ON_NODE:-128}
