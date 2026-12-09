#!/bin/bash
# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N124 download external data into $BSCCM_WORK on a JURECA login node (compute nodes have no internet). Resumable (curl -C -),
#   size-checked against the BioImage Archive listing (N077 filelist.json) and Dryad sha256 (scripts/fetch.py).
#   S-BIAD452: zarr per-cell stores + IDEAS .fcs (compensated intensities) + .daf (manual gating); the raw .cif (19 GB) is skipped.
#   BSCCM-coherent: Dryad v13 BSCCM-coherent.tar.gz chunks (needs ~/.dryad_credentials).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../../.." && pwd)
source "$R/scripts/jureca/env.sh"
W=$BSCCM_WORK; X=$W/external/sbiad452; mkdir -p $X
BASE=https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/452/S-BIAD452/Files
FL=$(ls $R/.agent-research/results/N077-*/filelist.json)
python3 -I - "$FL" > $D/sbiad452_wanted.tsv <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); fs = d if isinstance(d, list) else d.get('files', d)
for f in fs:
    p = f.get('path') or f.get('name'); s = f.get('size')
    if p.endswith('.cif'): continue
    print(f"{s}\t{p}")
EOF
echo "[$(date +%T)] S-BIAD452: $(wc -l < $D/sbiad452_wanted.tsv) files"
fail=0
while IFS=$'\t' read -r size p; do
  rel=${p#human_wbc_ifc/}; out=$X/$rel; mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then echo "OK $rel (cached)"; continue; fi
  for a in 1 2 3 4 5; do
    curl -sSfL -C - --retry 5 --retry-delay 10 -o "$out" "$BASE/$p" && break
  done
  if [ "$(stat -c %s "$out" 2>/dev/null)" = "$size" ]; then echo "OK $rel"; else echo "FAIL $rel"; fail=1; fi
done < $D/sbiad452_wanted.tsv
echo "[$(date +%T)] S-BIAD452 done (fail=$fail)"
source ~/.dryad_credentials
cd $R && python3 -I scripts/fetch.py BSCCM-coherent.tar.gz_chunk $W/dryad_coherent 4
echo "[$(date +%T)] BSCCM-coherent done (rc=$?)"
