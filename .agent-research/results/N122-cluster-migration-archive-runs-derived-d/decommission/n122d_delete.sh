#!/bin/bash
# N122 decommission step 3 (user 2026-12-08: "delete everything related to the project from this cluster"). Runs ONLY if the HF
# upload check passed (n122d_upload_check.csv all True). Deletes every BSCCM copy on Helma EXCEPT the repo ~/BSCCM, which is deleted
# by hand after the records commit is pushed (git ls-remote == HEAD). Logs before/after evidence to n122d_delete.log (next to this script).
set -u
D=$(cd "$(dirname "$0")" && pwd); LOG=$D/n122d_delete.log; H=/home/hpc/v181bb/v181bb10
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
python3 -c "import csv,sys; r=list(csv.DictReader(open('$D/n122d_upload_check.csv'))); sys.exit(0 if r and all(x['ok']=='True' for x in r) else 1)" \
  || { log "ABORT: n122d_upload_check.csv is not all True"; exit 1; }
TARGETS="/hnvme/workspace/v181bb10-bsccm /home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08 /home/vault/v181bb/v181bb10/git_bundles/BSCCM.bundle
$H/bsccm_deliverables $H/bsccm_runs $H/.cache/huggingface/hub/models--Jetzu77--BSCCM"
for t in $TARGETS; do log "before: $(du -sh --apparent-size $t 2>/dev/null | cut -f1) $t"; done
for t in $TARGETS; do [ -e $t ] && rm -rf $t; done   # data first (no interactive prompt), then release the now-empty workspace entry
timeout 120 ws_release -F hnvme bsccm < /dev/null 2>&1 | tee -a $LOG
rc=0; for t in $TARGETS; do if [ -e $t ]; then log "STILL PRESENT: $t"; rc=1; else log "deleted: $t"; fi; done
log "ws_list bsccm entries: $(ws_list 2>/dev/null | grep -c 'id: bsccm')"
log "rc=$rc"; exit $rc
