#!/bin/bash
# N122 decommission step 1: bundle every non-reproducible BSCCM record that is not yet on GitHub/HF into ONE tar for HF
# (records/bsccm_records_2026-12-08.tar): git-ignored repo logs/, .git/gate review records, ~/bsccm_deliverables, ~/bsccm_runs,
# workspace agent-research-large/ logs/ scripts/ wandb/, every SMALL run file (no *.pt, *.npy, features.npz, nothing already in the HF
# predictions tar, not the three packed run archives n054v3_n057/n056v2/n058), and the BSCCM Claude memory notes.
# Secret scan of all text members first; aborts on a hit.
set -euo pipefail
H=/home/hpc/v181bb/v181bb10; W=/hnvme/workspace/v181bb10-bsccm; ST=$W/hf_stage_n122d; mkdir -p $ST/records
L=$ST/filelist.txt; : > $L
add() { find "$@" -type f >> $L; }
cd /
find $H/BSCCM/.git/gate -type f \( -name verdict.json -o -name findings.json -o -name handback.md \) >> $L   # review records only, no raw agent transcripts
add $H/BSCCM/logs $H/bsccm_deliverables $H/bsccm_runs $W/agent-research-large $W/logs $W/scripts $W/wandb
find $W/runs -type f ! -name '*.pt' ! -name '*.npy' ! -name features.npz ! -name result.json ! -name eval_preds.npz ! -name eval_preds_adabn.npz \
  ! -name train_preds.npz ! -name test_preds.npz ! -name oof_preds.npz ! -name n058_main.tar ! -name archive_n054v3_n057_runs.tar ! -name n056v2_main.tar >> $L
ls $H/.claude/projects/-home-hpc-v181bb-v181bb10/memory/*bsccm* >> $L
sed -i "s,^/,," $L   # relative to / so --transform sees stable names
echo "files: $(wc -l < $L), bytes: $(xargs -a $L -d '\n' du -cb | tail -1)"
# secret scan (text-like files only)
: "${SCAN_PRIVATE:?set SCAN_PRIVATE to a regex of private strings (e.g. the user id); never stored in a file}"
HITS=$(xargs -a $L -d '\n' grep -I -l -E "hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----$|${SCAN_PRIVATE}|WANDB_API_KEY=[a-f0-9]" 2>/dev/null || true)
if [ -n "$HITS" ]; then echo "SECRET SCAN HITS:"; echo "$HITS"; exit 3; fi; echo "secret scan clean"
tar cf $ST/records/bsccm_records_2026-12-08.tar --files-from=$L --transform "s|^home/hpc/v181bb/v181bb10/|home/|" --transform "s|^hnvme/workspace/v181bb10-bsccm/|workspace/|"
tar tf $ST/records/bsccm_records_2026-12-08.tar | wc -l; ls -la $ST/records/
