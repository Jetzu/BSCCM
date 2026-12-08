#!/bin/bash
# N122: archive the BSCCM /hnvme workspace to the vault before the cluster move. Resumable: each group is written to
# <name>.tar.part, verified (file count + byte total of the listing == source), then renamed to <name>.tar; finished groups are skipped.
# Not archived (public, re-downloadable): BSCCM.zarr.zip (205G) and dl/ (the BSCCM.tar.gz download chunks, 197G); pack/ (405G) is
# regenerated from the zarr by the N001 pack scripts.
# usage: bash n122_vault_archive.sh   (run in the background; log -> $V/archive.log)
# NOTE (gate 37d5b52f XF1): as run on 2026-12-08 this script logs 'ALL DONE' and exits 0 even after a group failed its inline check;
# 9 groups failed it only because tar lists symlinks. Evidence of record: n122_vault_check.py (independent, sha256) -> n122_vault_check.csv.
set -u
S=/hnvme/workspace/v181bb10-bsccm; V=/home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08
mkdir -p $V; cd $S || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a $V/archive.log; }
grp() {   # grp NAME path...   (paths relative to $S)
  local name=$1; shift
  if [ -f $V/$name.tar ]; then log "skip $name (done)"; return 0; fi
  local n_src b_src n_tar b_tar
  n_src=$(find "$@" -type f | wc -l); b_src=$(find "$@" -type f -printf '%s\n' | awk '{s+=$1}END{printf "%d", s}')
  log "start $name: $n_src files, $b_src bytes"
  ionice -c3 nice -n19 tar cf $V/$name.tar.part "$@" || { log "FAIL tar $name"; return 1; }
  read n_tar b_tar < <(tar tvf $V/$name.tar.part | awk '$1 !~ /^d/ {n++; s+=$3} END {printf "%d %d\n", n, s}')
  if [ "$n_tar" = "$n_src" ] && [ "$b_tar" = "$b_src" ]; then
    mv $V/$name.tar.part $V/$name.tar; find "$@" -type f -printf '%s %p\n' > $V/$name.manifest.txt
    log "ok $name ($n_tar files, $b_tar bytes)"
  else log "FAIL verify $name: src $n_src/$b_src tar $n_tar/$b_tar"; return 1; fi
}
# 1. derived data at the workspace top level (targets, normalisation, metadata, backgrounds, fluor aux) + README
grp derived $(ls -p | grep -v / | grep -v -x -e BSCCM.zarr.zip)
# 2. runs, newest items first (one tar per item decade)
for g in n11 n10 n09 n08 n07 n06 n05 n04 n03 n02 n01 n00; do grp runs_${g}x $(ls -d runs/${g}[0-9]*); done
grp runs_misc $(ls -d runs/* | grep -v -E '^runs/n[0-9]{3}')
# 3. env (container + recipe), external datasets/packs, pretrained models
grp env env
grp external external
grp models models
log "ALL DONE"; ls -la $V >> $V/archive.log
