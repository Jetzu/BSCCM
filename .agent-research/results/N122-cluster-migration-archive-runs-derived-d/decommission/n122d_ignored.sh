#!/bin/bash
# N122 decommission addendum: git-ignored result arrays (.agent-research/results/**/*.npz) + records written after the records
# tar was built (2026-12-09 07:26): logs/ files and .git/gate verdict/findings/handback. Real files -> HF records/bsccm_records_ignored_2026-12-09.tar (secret scan, re-download, member-wise sha256).
# Symlinks (into the deleted workspace agent-research-large/) are not re-packed: their targets are checked to be members of the
# HF records tar records/bsccm_records_2026-12-08.tar (workspace/... names), downloaded at the pinned HF commit that the
# member-wise source check n122d_upload_check.csv verified (191ac576; must still be the file's last commit). Result: n122d_ignored_check.csv.
# Run: SCAN_PRIVATE='<regex>' bash n122d_ignored.sh   (the private pattern is never stored)
set -euo pipefail
: "${SCAN_PRIVATE:?set SCAN_PRIVATE to the private-string regex}"
R=$HOME/BSCCM; D=$R/.agent-research/results/N122-cluster-migration-archive-runs-derived-d/decommission
T=/home/vault/v181bb/v181bb10/n122d_tmp; rm -rf "$T"; mkdir -p "$T/stage/records" "$T/dl"   # vault: /home is over soft quota
NAME=bsccm_records_ignored_2026-12-09.tar
cd "$R"
{ git status --ignored --short | sed -n 's/^!! //p' | grep '^\.agent-research/results/.*\.npz$'; find logs -type f -newermt '2026-12-09 07:26'
  find .git/gate -type f -newermt '2026-12-09 07:26' \( -name verdict.json -o -name findings.json -o -name handback.md \); } > "$T/all.txt"
: > "$T/list.txt"; : > "$T/links.tsv"
while read -r p; do if [ -L "$p" ]; then printf '%s\t%s\n' "$p" "$(readlink "$p")" >> "$T/links.tsv"; else echo "$p" >> "$T/list.txt"; fi; done < "$T/all.txt"
echo "entries: $(wc -l < "$T/all.txt"), real files: $(wc -l < "$T/list.txt"), symlinks: $(wc -l < "$T/links.tsv")"
# secret scan: text files by grep, npz by loading every array and scanning string/object arrays and keys
TXT=$(grep -v '\.npz$' "$T/list.txt" || true)
if [ -n "$TXT" ]; then rc=0; grep -I -lE "hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----$|WANDB_API_KEY=[a-f0-9]|${SCAN_PRIVATE}" $TXT || rc=$?
  [ $rc -eq 1 ] || { echo "SECRET SCAN: hit or grep error (rc=$rc)"; exit 1; }; fi
echo "text secret scan clean ($(echo "$TXT" | wc -l) files)"
PY="$HOME/miniforge3/envs/triad/bin/python -I"
$PY - "$T/list.txt" <<'EOF'
import sys, os, re, numpy as np
pat = re.compile(os.environ["SCAN_PRIVATE"])
bad = 0
for p in open(sys.argv[1]).read().split():
    if not p.endswith(".npz"): continue
    with np.load(p, allow_pickle=True) as z:  # own files (written by this project), object arrays present
        for k in z.files:
            a = z[k]
            if a.dtype.kind in "USO" and any(pat.search(str(x)) for x in a.ravel()): bad += 1; print("HIT", p, k)
            if pat.search(k): bad += 1; print("HIT key", p, k)
print("npz scan hits:", bad); sys.exit(1 if bad else 0)
EOF
tar cf "$T/stage/records/$NAME" -T "$T/list.txt"
HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_OFFLINE=0 env -u HF_HOME $PY - "$T" "$NAME" "$R" "$D/n122d_ignored_check.csv" <<'EOF'
import sys, hashlib, tarfile, csv
from huggingface_hub import HfApi, hf_hub_download
T, NAME, R, OUT = sys.argv[1:]
api = HfApi(); repo = "Jetzu77/BSCCM"
api.upload_file(path_or_fileobj=f"{T}/stage/records/{NAME}", path_in_repo=f"records/{NAME}", repo_id=repo,
                commit_message="N122 decommission: git-ignored result arrays + late logs")
sha = lambda b: hashlib.sha256(b).hexdigest()
dl = hf_hub_download(repo, f"records/{NAME}", cache_dir=f"{T}/dl")
rows = [("records/" + NAME, "whole_tar_sha256", sha(open(dl, "rb").read()) == sha(open(f"{T}/stage/records/{NAME}", "rb").read()))]
src = open(f"{T}/list.txt").read().split("\n"); src = [s for s in src if s]
with tarfile.open(dl) as tf:
    mem = {m.name: m for m in tf.getmembers() if m.isfile()}
    rows.append(("records/" + NAME, "member_set_equals_list", set(mem) == set(src)))
    for p in src:
        rows.append((p, "member_sha256", p in mem and sha(tf.extractfile(mem[p]).read()) == sha(open(f"{R}/{p}", "rb").read())))
links = [l.split("\t") for l in open(f"{T}/links.tsv").read().split("\n") if l]
if links:
    RP, PIN = "records/bsccm_records_2026-12-08.tar", "191ac576b3105aa1b167c45b34093c7bf4ed0b20"
    info = api.get_paths_info(repo, [RP], expand=True)[0]
    rows.append((RP, "last_commit_is_verified_pin", info.last_commit.oid == PIN))
    rec = hf_hub_download(repo, RP, revision=PIN, cache_dir=f"{T}/dl")
    rows.append((RP, "download_sha256_equals_lfs_sha256", sha(open(rec, "rb").read()) == info.lfs.sha256))
    with tarfile.open(rec) as tf:
        rmem = {m.name: m.size for m in tf.getmembers() if m.isfile()}
    pre = "/hnvme/workspace/v181bb10-bsccm/"
    for p, tgt in links:
        name = "workspace/" + tgt[len(pre):] if tgt.startswith(pre) else None
        rows.append((p, "symlink_target_in_records_tar:" + (name or tgt), name in rmem and rmem[name] > 0))
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path", "check", "ok"]); w.writerows(rows)
ok = all(r[2] for r in rows)
print(f"checks {sum(r[2] for r in rows)}/{len(rows)}", "ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
EOF
rm -rf "$T"
