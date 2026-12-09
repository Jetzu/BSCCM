#!/bin/bash
# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N124 second pass for S-BIAD452 zarr stores. EBI lists the 9 per-part stores as directories "*.zarr" but serves them as
#   on-the-fly "*.zarr.zip" (sizes differ from filelist.json), and some EBI front ends refuse connections -> --retry-connrefused.
#   Integrity = `unzip -tq` instead of the listed size. Resumable; re-run until every line says OK.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
X=/p/scratch/hai_1421/bsccm/external/sbiad452
BASE=https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/452/S-BIAD452/Files
for p in $(grep zarr "$D/sbiad452_wanted.tsv" | cut -f2 | grep -v parquet); do
  rel=${p#human_wbc_ifc/}; case $rel in *.zarr) rel=$rel.zip; p=$p.zip;; esac
  out=$X/$rel; mkdir -p "$(dirname "$out")"
  if [ -f "$out.ok" ]; then echo "OK $rel (cached)"; continue; fi
  for a in $(seq 1 20); do
    curl -sSfL -C - --retry 10 --retry-connrefused --retry-delay 15 -o "$out" "$BASE/$p" && break
    sleep 20
  done
  if unzip -tq "$out" >/dev/null 2>&1; then touch "$out.ok"; echo "OK $rel $(stat -c %s "$out")"; else echo "FAIL $rel"; fi
done
P=$X/zarr/features.parquet
[ -s "$P" ] || curl -sSfL -C - --retry 10 --retry-connrefused --retry-delay 15 -o "$P" "$BASE/human_wbc_ifc/zarr/features.parquet"
echo "[$(date +%T)] zarr retry pass done"
