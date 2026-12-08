#!/bin/bash
# N115: L plain s0 recipe + DSU p=.5 after ConvNeXt stages 2,3, both directions (same seed as the control n110_cnxl_plain_s0).
set -euo pipefail; D=$(cd "$(dirname "$0")" && pwd); cd $D
for d in b10 b01; do J=$(SRC=n110_cnxl_plain_s0_$d OUT=n115_cnxl_plain_dsu_s0_$d OVR="dsu=0.5 dsu_stages=2,3" sbatch --parsable -J n115_dsu_$d n115_ft.sbatch); echo "$J n115_cnxl_plain_dsu_s0_$d (from n110_cnxl_plain_s0_$d) OVR=dsu=0.5 dsu_stages=2,3" >> jobs.txt; done; cat jobs.txt
