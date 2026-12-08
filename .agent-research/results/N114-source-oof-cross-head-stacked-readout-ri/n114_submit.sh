#!/bin/bash
# N114: L plain s0 recipe with source split 2 held out (OOF predictions for the source-fitted stacker), both directions.
set -euo pipefail; D=$(cd "$(dirname "$0")" && pwd); cd $D
for d in b10 b01; do J=$(SRC=n110_cnxl_plain_s0_$d OUT=n114_cnxl_plain_s0_ho2_$d OVR="holdout_split=2" sbatch --parsable -J n114_ho2_$d n114_ft.sbatch); echo "$J n114_cnxl_plain_s0_ho2_$d (from n110_cnxl_plain_s0_$d) OVR=holdout_split=2" >> jobs.txt; done; cat jobs.txt
