#!/bin/bash
# Origin: cc (Claude Code, 2026-12-09) - port of the FAU submit scripts n110_submit_ft_B4.sh, n115/n116/n117/n119_submit.sh.
# Purpose: N123 resubmit the 21 pre-registered, gate-passed fine-tunes on JURECA dc-hwai, 4 single-GPU runs per node.
#   Same SRC / OUT / OVR triples as the original submit scripts (recipes rebuilt by N099 n099_cmd.py from each source run's
#   result.json); only the cluster changes: scripts/jureca/gpu_job.sbatch instead of <item>_ft.sbatch + preempt-run.sh.
#   usage (from anywhere):  BSCCM_resubmit_cc.sh [--dry-run]
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../../.." && pwd)
source "$R/scripts/jureca/env.sh"
W=$BSCCM_WORK; RES=$R/.agent-research/results
D9=$(ls -d $RES/N099-*); D116=$(ls -d $RES/N116-*)
DRY=${1:-}

# preconditions: data + encoders the recipes read (the FAU scripts assumed them)
need=( $W/targets_v5cx_v10.npz $W/cellmeta.npz $W/led_norm.npz $W/backgrounds_p50.npy $W/pack/led_array.npy $W/pack/dpc.npy
       $W/runs/n110_ssl_cnxl_200_ex0/encoder_final.pt $W/runs/n110_ssl_cnxl_200_ex1/encoder_final.pt
       $W/runs/n110_ssl_cnxb_400_ex0/encoder_final.pt $W/runs/n110_ssl_cnxb_400_ex1/encoder_final.pt )
miss=0; for f in "${need[@]}"; do [ -e "$f" ] || { echo "missing: $f" >&2; miss=1; }; done
if [ $miss = 1 ]; then
  [ "$DRY" = --dry-run ] && echo "(dry run continues despite missing inputs)" >&2 || { echo "N123: preconditions not met, nothing submitted" >&2; exit 1; }
fi

# SRC|OUT|OVR, verbatim from the original submit scripts
L=()
for d in b10 b01; do for w in 02 10; do W_=$([ $w = 02 ] && echo 0.2 || echo 1.0)
  L+=("n110_cnxl_plain_s0_$d|n119_cnxl_plain_rnc${w}_s0_$d|rnc=w=$W_"); done; done                               # N119 (4)
E10=$W/runs/n110_ssl_cnxb_400_ex0/encoder_final.pt; E01=$W/runs/n110_ssl_cnxb_400_ex1/encoder_final.pt
L+=("n085_cnxs120_plain_s0_b10|n110_cnxb4_plain_s0_b10|arch=convnext_base init_ssl=$E10 seed=0"                    # N110 B400 (8)
    "n085_cnxs120_plain_s1_b10|n110_cnxb4_plain_s1_b10|arch=convnext_base init_ssl=$E10 seed=1"
    "n085_cnxs120_tpfov_s0_b10|n110_cnxb4_tpfov_s0_b10|arch=convnext_base init_ssl=$E10"
    "n085_cnxs120_panel_s0_b10|n110_cnxb4_panel_s0_b10|arch=convnext_base init_ssl=$E10"
    "n083_cnxs120_s0_b01|n110_cnxb4_plain_s0_b01|arch=convnext_base init_ssl=$E01 seed=0"
    "n083_cnxs120_s0_b01|n110_cnxb4_plain_s1_b01|arch=convnext_base init_ssl=$E01 seed=1"
    "n085_cnxs120_tpfov_s0_b01|n110_cnxb4_tpfov_s0_b01|arch=convnext_base init_ssl=$E01"
    "n085_cnxs120_panel_s0_b01|n110_cnxb4_panel_s0_b01|arch=convnext_base init_ssl=$E01")
while IFS=, read -r d lin n ns fr ep; do [ "$d" = direction ] && continue; Z=1; [ "$lin" = lymph ] && Z=2          # N116 (6)
  L+=("n110_cnxl_plain_s0_$d|n116_cnxl_spec_${lin}_$d|train_rows=$D116/rows_${lin}_$d.npy zoom=$Z epochs=$ep")
done < $D116/gate_counts.csv
for d in b10 b01; do L+=("n110_cnxl_plain_s0_$d|n115_cnxl_plain_dsu_s0_$d|dsu=0.5 dsu_stages=2,3"); done            # N115 (2)
L+=("n110_cnxl_plain_s0_b01|n117_cnxl_plain_wcls0_s0_b01|w_cls=0")                                                   # N117 (1)
echo "N123: ${#L[@]} fine-tunes"

# build commands (4 per node file); skip runs that already finished (eval_preds.npz present)
mkdir -p $D/cmds; rm -f $D/cmds/BSCCM_node*.txt; n=0; k=0; f=
for e in "${L[@]}"; do IFS='|' read -r SRC OUT OVR <<< "$e"
  [ -f $W/runs/$SRC/result.json ] || { echo "missing source run $SRC" >&2; exit 1; }
  if [ -f $W/runs/$OUT/eval_preds.npz ]; then echo "done already: $OUT"; continue; fi
  if (( n % 4 == 0 )); then k=$((k+1)); f=$D/cmds/BSCCM_node$k.txt; : > $f; fi
  python3 -I $D9/n099_cmd.py $W/runs/$SRC $W/runs/$OUT $OVR >> $f; echo "  node$k  $OUT  (from $SRC)  OVR=$OVR"; n=$((n+1))
done
[ "$DRY" = --dry-run ] && { echo "dry run: command files in $D/cmds, nothing submitted"; exit 0; }
cd $R; mkdir -p logs
for c in $D/cmds/BSCCM_node*.txt; do [ -s $c ] || continue
  J=$(CMDS=$c sbatch --parsable -J n123_$(basename $c .txt | sed s/BSCCM_//) --time=06:00:00 scripts/jureca/gpu_job.sbatch)
  echo "$J $(basename $c): $(grep -o -- '--out [^ ]*' $c | awk '{print $2}' | xargs -n1 basename | tr '\n' ' ')" | tee -a $D/jobs.txt
done
