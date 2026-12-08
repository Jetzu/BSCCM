#!/bin/bash
# N122 (gate 783553d3 XF1/XF2): structural check of the 18 vault tars, complementing n122_vault_check.py (content).
# Each tar must list with exit 0 (no truncation / malformed header), contain only regular files, symlinks, hard links and dirs,
# and have no duplicate member names. Exits 1 on any failure.
V=/home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08; rc=0
for t in $V/*.tar; do
  l=$(tar tvf $t 2>&1); e=$?
  types=$(echo "$l" | cut -c1 | sort | uniq -c | tr -s ' ' | tr '\n' ' ')
  bad=$(echo "$l" | cut -c1 | grep -v -c '[-ldh]'); dup=$(tar tf $t | sort | uniq -d | wc -l)
  [ $e -eq 0 ] && [ $bad -eq 0 ] && [ $dup -eq 0 ] && s=PASS || { s=FAIL; rc=1; }
  echo "$(basename $t) $s tar_exit=$e other_types=$bad duplicates=$dup types: $types"
done
echo "rc=$rc"; exit $rc
