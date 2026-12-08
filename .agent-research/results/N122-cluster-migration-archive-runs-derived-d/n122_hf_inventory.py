"""N122 (gate 783553d3 XF4): bind the HF check to commits. Files added between the last commit before the N122 upload and HF main HEAD
must be exactly the 83 paths checked in n122_hf_check.csv (README.md changed, nothing else). usage: python3 -I n122_hf_inventory.py"""
import os, csv, sys
from huggingface_hub import HfApi
HERE = os.path.dirname(os.path.abspath(__file__)); a = HfApi(); R = 'Jetzu77/BSCCM'
cs = a.list_repo_commits(R); i = next(k for k, c in enumerate(cs) if c.title.startswith('N122: E12 members'))
head, up, before = cs[0].commit_id, cs[i].commit_id, cs[i + 1].commit_id
f_before, f_head = set(a.list_repo_files(R, revision=before)), set(a.list_repo_files(R, revision=head))
checked = {r['path'] for r in csv.DictReader(open(f'{HERE}/n122_hf_check.csv')) if r['path'] != 'ALL_NEW_PATHS'}
added, removed = f_head - f_before, f_before - f_head
ok = added == checked and not removed
print(f'commits: before={before} upload={up} head={head} ({i} later commits: {[c.title for c in cs[:i]]})')
print(f'files before {len(f_before)}, head {len(f_head)}, added {len(added)}, removed {len(removed)}, checked {len(checked)}, added==checked {added == checked}')
print('PASS' if ok else f'FAIL extra={sorted(added - checked)[:5]} missing={sorted(checked - added)[:5]} removed={sorted(removed)[:5]}'); sys.exit(0 if ok else 1)
