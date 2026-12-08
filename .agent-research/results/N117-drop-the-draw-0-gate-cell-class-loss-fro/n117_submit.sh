#!/bin/bash
# N117: b01 L plain s0 recipe with --w-cls 0 (gate loss off).
set -euo pipefail; D=$(cd "$(dirname "$0")" && pwd); cd $D
J=$(SRC=n110_cnxl_plain_s0_b01 OUT=n117_cnxl_plain_wcls0_s0_b01 OVR="w_cls=0" sbatch --parsable -J n117_wcls0_b01 n117_ft.sbatch); echo "$J n117_cnxl_plain_wcls0_s0_b01 (from n110_cnxl_plain_s0_b01) OVR=w_cls=0" >> jobs.txt; cat jobs.txt
