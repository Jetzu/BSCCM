#!/bin/bash
# Submit the 8 N110 B400 fine-tunes once both continued ConvNeXt-B SSL encoders exist (recipes = the N085 ConvNeXt-S members with arch convnext_base + the B400 encoder).
set -euo pipefail
W=/hnvme/workspace/v181bb10-bsccm/runs; D=$(cd "$(dirname "$0")" && pwd); cd $D
for ex in 0 1; do [ -f $W/n110_ssl_cnxb_400_ex$ex/encoder_final.pt ] || { echo "missing encoder ex$ex"; exit 1; }; done
E10=$W/n110_ssl_cnxb_400_ex0/encoder_final.pt; E01=$W/n110_ssl_cnxb_400_ex1/encoder_final.pt
sub() { J=$(SRC=$1 OUT=$2 OVR="$3" sbatch --parsable -J $2 n110_ft.sbatch); echo "$J $2 (from $1) OVR=$3" >> jobs.txt; }
sub n085_cnxs120_plain_s0_b10 n110_cnxb4_plain_s0_b10 "arch=convnext_base init_ssl=$E10 seed=0"
sub n085_cnxs120_plain_s1_b10 n110_cnxb4_plain_s1_b10 "arch=convnext_base init_ssl=$E10 seed=1"
sub n085_cnxs120_tpfov_s0_b10 n110_cnxb4_tpfov_s0_b10 "arch=convnext_base init_ssl=$E10"
sub n085_cnxs120_panel_s0_b10 n110_cnxb4_panel_s0_b10 "arch=convnext_base init_ssl=$E10"
sub n083_cnxs120_s0_b01 n110_cnxb4_plain_s0_b01 "arch=convnext_base init_ssl=$E01 seed=0"
sub n083_cnxs120_s0_b01 n110_cnxb4_plain_s1_b01 "arch=convnext_base init_ssl=$E01 seed=1"
sub n085_cnxs120_tpfov_s0_b01 n110_cnxb4_tpfov_s0_b01 "arch=convnext_base init_ssl=$E01"
sub n085_cnxs120_panel_s0_b01 n110_cnxb4_panel_s0_b01 "arch=convnext_base init_ssl=$E01"
tail -8 jobs.txt
