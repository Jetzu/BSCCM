#!/bin/bash
# N122: verify every <name>.tar.part left by n122_vault_archive*.sh and promote it to <name>.tar. Their inline check counted symlinks in
# the tar listing (wandb latest-run links, n107 ckpt.pt links) but not in `find -type f`, so groups with symlinks failed with equal bytes.
# Here: regular files (tar mode '-') of the archive vs `find -type f` over the same top-level members: count, total bytes, and the
# per-path size list must all match. Exits 1 if any group fails (gate 37d5b52f XF1). Superseded as the evidence of record by
# n122_vault_check.py (member set recomputed from the source selection, sha256 + symlink targets).
set -u; rc=0
S=/hnvme/workspace/v181bb10-bsccm; V=/home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08; cd $S || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a $V/archive.log; }
for p in $V/*.tar.part; do
  [ -e "$p" ] || continue; name=$(basename $p .tar.part)
  tar tvf $p | awk '$1 ~ /^-/ {print $3, $6}' | sort -k2 > /tmp/n122_tar_$$.txt
  mem=$(awk '{print $2}' /tmp/n122_tar_$$.txt | awk -F/ '{print ($1=="runs") ? $1"/"$2 : $1}' | sort -u)
  find $mem -type f -printf '%s %p\n' | sort -k2 > /tmp/n122_src_$$.txt
  if cmp -s /tmp/n122_tar_$$.txt /tmp/n122_src_$$.txt; then
    mv $p $V/$name.tar; cp /tmp/n122_src_$$.txt $V/$name.manifest.txt
    log "ok $name (verified: $(wc -l < /tmp/n122_src_$$.txt) regular files, $(awk '{s+=$1}END{printf "%d", s}' /tmp/n122_src_$$.txt) bytes, per-path sizes equal; symlinks kept as links)"
  else log "FAIL re-verify $name: $(diff /tmp/n122_tar_$$.txt /tmp/n122_src_$$.txt | head -3 | tr '\n' ' ')"; rc=1; fi
done
rm -f /tmp/n122_tar_$$.txt /tmp/n122_src_$$.txt
log "verify pass done (rc=$rc)"; ls -la $V | tee -a $V/archive.log; exit $rc
