#!/bin/bash
# Origin: cc (Claude Code, 2026-12-09) - adapted from N123 BSCCM_resubmit_cc.sh.
# Purpose: N130 rebuild every b01 run of E14 with --w-cls 0 (OVR w_cls=0), 4 single-GPU runs per dc-hwai node.
#   usage: BSCCM_submit_wcls0_cc.sh [--dry-run]
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../../.." && pwd)
source "$R/scripts/jureca/env.sh"
W=$BSCCM_WORK; D9=$(ls -d $R/.agent-research/results/N099-*); DRY=${1:-}
RUNS=(n048_v9_base n048_v9_zoom2 n053_cytoland n063_tpfov_s2 n063_panel_s2 n063_tpfov_s3 n063_panel_s3
      n065_tpfov_z2 n065_panel_z2 n065_tpfov_cyto n065_panel_cyto n083_cnxs120_s0 n084_cnxs120_s1
      n085_cnxs120_tpfov_s0 n085_cnxs120_panel_s0
      n103_cnxb_plain_s0 n103_cnxb_plain_s1 n103_cnxb_tpfov_s0 n103_cnxb_panel_s0
      n110_cnxl_plain_s0 n110_cnxl_plain_s1 n110_cnxl_tpfov_s0 n110_cnxl_panel_s0
      n110_cnxb4_plain_s0 n110_cnxb4_plain_s1 n110_cnxb4_tpfov_s0 n110_cnxb4_panel_s0)
mkdir -p $D/cmds; rm -f $D/cmds/BSCCM_node*.txt; n=0; k=0; f=
for r in "${RUNS[@]}"; do SRC=${r}_b01; OUT=n130_${r}_wcls0_b01
  [ -f $W/runs/$SRC/result.json ] || { echo "missing source run $SRC" >&2; exit 1; }
  wc=$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));a=d.get('args',d.get('config',d));print(a.get('w_cls','NA'))" $W/runs/$SRC/result.json)
  if [ "$wc" = 0 ] || [ "$wc" = 0.0 ]; then echo "skip $SRC (w_cls already 0)"; continue; fi
  [ -f $W/runs/$OUT/eval_preds.npz ] && { echo "done already: $OUT"; continue; }
  if (( n % 4 == 0 )); then k=$((k+1)); f=$D/cmds/BSCCM_node$k.txt; : > $f; fi
  python3 -I $D9/n099_cmd.py $W/runs/$SRC $W/runs/$OUT w_cls=0 >> $f; echo "  node$k $OUT (w_cls was $wc)"; n=$((n+1))
done
# every file path a command reads must exist
miss=0; for p in $(grep -ohE -- '--(init[-_][a-z]+|train[-_]rows|targets)[= ]+[^ ]+' $D/cmds/*.txt | awk '{print $NF}' | sed 's/.*=//' | sort -u); do
  [ -e "$p" ] || [ -e "$W/$p" ] || { echo "missing input: $p" >&2; miss=1; }; done
[ $miss = 1 ] && { echo "N130: inputs missing, nothing submitted" >&2; exit 1; }
[ "$DRY" = --dry-run ] && { echo "dry run: $n commands in $D/cmds"; exit 0; }
cd $R; mkdir -p logs
for c in $D/cmds/BSCCM_node*.txt; do [ -s $c ] || continue
  J=$(CMDS=$c sbatch --parsable -J n130_$(basename $c .txt | sed s/BSCCM_//) --time=06:00:00 scripts/jureca/gpu_job.sbatch)
  echo "$J $(basename $c): $(grep -o -- '--out [^ ]*' $c | awk '{print $2}' | xargs -n1 basename | tr '\n' ' ')" | tee -a $D/jobs.txt
done
