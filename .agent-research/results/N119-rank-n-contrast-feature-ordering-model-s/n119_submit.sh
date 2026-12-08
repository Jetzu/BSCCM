#!/bin/bash
# N119 pre-registered runs: n110_cnxl_plain_s0_<d> recipe (seed 0) + --rnc w=0.2 (PRIMARY) / w=1.0 (secondary), both directions.
set -euo pipefail; D=$(cd "$(dirname "$0")" && pwd); cd $D
for d in b10 b01; do for w in 02 10; do
  W_=$([ $w = 02 ] && echo 0.2 || echo 1.0)
  J=$(SRC=n110_cnxl_plain_s0_$d OUT=n119_cnxl_plain_rnc${w}_s0_$d OVR="rnc=w=$W_" sbatch --parsable -J n119_rnc${w}_$d n119_ft.sbatch)
  echo "$J n119_cnxl_plain_rnc${w}_s0_$d (from n110_cnxl_plain_s0_$d) OVR=rnc=w=$W_" >> jobs.txt
done; done; cat jobs.txt
