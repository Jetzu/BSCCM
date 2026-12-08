#!/bin/bash
# N122 addendum: workspace dirs that n122_vault_archive.sh does not cover (agent-research-large, emb, logs, scripts, wandb).
# Same resumable/verified scheme; writes misc_dirs.tar next to the main archive. Not archived: dl_tiny/ (sample of the public download),
# hf_stage_n122/ (staging copy of what is on HF).
set -u
S=/hnvme/workspace/v181bb10-bsccm; V=/home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08; name=misc_dirs
mkdir -p $V; cd $S || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a $V/archive.log; }
[ -f $V/$name.tar ] && { log "skip $name (done)"; exit 0; }
set -- agent-research-large emb logs scripts wandb
n_src=$(find "$@" -type f | wc -l); b_src=$(find "$@" -type f -printf '%s\n' | awk '{s+=$1}END{printf "%d", s}')
log "start $name: $n_src files, $b_src bytes"
ionice -c3 nice -n19 tar cf $V/$name.tar.part "$@" || { log "FAIL tar $name"; exit 1; }
read n_tar b_tar < <(tar tvf $V/$name.tar.part | awk '$1 !~ /^d/ {n++; s+=$3} END {printf "%d %d\n", n, s}')
if [ "$n_tar" = "$n_src" ] && [ "$b_tar" = "$b_src" ]; then
  mv $V/$name.tar.part $V/$name.tar; find "$@" -type f -printf '%s %p\n' > $V/$name.manifest.txt; log "ok $name ($n_tar files, $b_tar bytes)"
else log "FAIL verify $name: src $n_src/$b_src tar $n_tar/$b_tar"; exit 1; fi
