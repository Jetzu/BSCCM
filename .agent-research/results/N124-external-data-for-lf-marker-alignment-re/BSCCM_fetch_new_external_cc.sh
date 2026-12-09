#!/bin/bash
# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N124 download of the two datasets found by the 2026-12-09 scout (data_scout_1209.md), login node only (compute has no internet):
#   (1) Cleanet imaging cytometry, Zenodo 15726118 (CC-BY-4.0): BD FACSDiscover A8 per-event TIFFs (LightLoss/FSC/SSC + fluorescence
#       imaging bands) + FCS with 26 unmixed markers (7/8 BSCCM targets); md5-checked against the Zenodo API.
#   (2) S-BIAD505 (BioImage Archive): Zeiss CellDiscoverer 7 whole-blood fields, brightfield/oblique/phase-gradient + DAPI/CD45/CD3/
#       CD4/CD8/CD19/Siglec-8; crawled from the EBI HTTP listing, resumable (curl -C -).
# Output: /p/scratch/hai_1421/bsccm/external/{cleanet,sbiad505}. Re-run until every line is OK.
set -uo pipefail
X=/p/scratch/hai_1421/bsccm/external
C=$X/cleanet; mkdir -p $C
CURL="curl -sSfL -C - --retry 10 --retry-connrefused --retry-delay 15"
curl -sS https://zenodo.org/api/records/15726118 | python3 -I -c "
import json,sys
for f in json.load(sys.stdin)['files']: print(f['checksum'].split(':')[1], f['links']['self'], f['key'], sep='\t')" > $C/files.tsv
while IFS=$'\t' read -r md5 url key; do
  out="$C/$key"
  if [ -f "$out.ok" ]; then echo "OK $key (cached)"; continue; fi
  for a in 1 2 3 4 5; do $CURL -o "$out" "$url" && break; sleep 20; done
  if [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ]; then touch "$out.ok"; echo "OK $key"; else echo "FAIL $key"; fi
done < $C/files.tsv
echo "[$(date +%T)] Cleanet done"
S=$X/sbiad505; mkdir -p $S
BASE=https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/505/S-BIAD505/Files/
python3 -I - "$BASE" > $S/files.txt <<'EOF'
import re, sys, urllib.request, time
base = sys.argv[1]; out = []
def ls(u):
    for a in range(10):
        try: return urllib.request.urlopen(u, timeout=60).read().decode()
        except Exception: time.sleep(10)
    raise SystemExit('listing failed: ' + u)
stack = [base]
while stack:
    u = stack.pop()
    for h in re.findall(r'href="([^"?]+)"', ls(u)):
        if h.startswith('/') or h.startswith('..') or h.startswith('http'): continue
        (stack if h.endswith('/') else out).append(u + h)
print('\n'.join(sorted(out)))
EOF
echo "[$(date +%T)] S-BIAD505: $(wc -l < $S/files.txt) files"
while read -r url; do
  rel=${url#$BASE}; out="$S/$rel"; mkdir -p "$(dirname "$out")"
  [ -f "$out.ok" ] && continue
  for a in 1 2 3 4 5; do $CURL -o "$out" "$url" && break; sleep 20; done
  [ -s "$out" ] && touch "$out.ok" && echo "OK $rel" || echo "FAIL $rel"
done < $S/files.txt
echo "[$(date +%T)] S-BIAD505 done"
