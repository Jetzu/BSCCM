#!/bin/bash
# N116 step 2: 3 lineage specialists per direction (L plain s0 recipe + --train-rows; lymph zoom 2), epochs from gate_counts.csv.
set -euo pipefail; D=$(cd "$(dirname "$0")" && pwd); cd $D
while IFS=, read -r d lin n ns fr ep; do
  [ "$d" = direction ] && continue
  Z=1; [ "$lin" = lymph ] && Z=2
  OUT=n116_cnxl_spec_${lin}_$d; OVR="train_rows=$D/rows_${lin}_$d.npy zoom=$Z epochs=$ep"
  J=$(SRC=n110_cnxl_plain_s0_$d OUT=$OUT OVR="$OVR" sbatch --parsable -J n116_${lin}_$d n116_ft.sbatch); echo "$J $OUT (from n110_cnxl_plain_s0_$d) OVR=$OVR" >> jobs.txt
done < gate_counts.csv; cat jobs.txt
