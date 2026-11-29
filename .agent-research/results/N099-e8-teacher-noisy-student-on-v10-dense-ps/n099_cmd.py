"""Print a train_lf.py command that reproduces a finished run's recipe (from its result.json args) with a new --out and overrides.
usage: n099_cmd.py SRC_RUN OUT [key=value ...]   (keys in result.json style, e.g. pseudo=/path pseudo_w=0.3 field_balance=1)"""
import json, shlex, sys
src, out, *ov = sys.argv[1:]
a = json.load(open(f'{src}/result.json'))['args']
for kv in ov:
    k, v = kv.split('=', 1); a[k] = v
a['out'] = out
cmd = ['scripts/train_lf.py']
for k, v in a.items():
    if k in ('dump_features', 'dump_train_preds', 'adabn') or v is None: continue
    f = '--' + k.replace('_', '-')
    if isinstance(v, bool):
        if v: cmd.append(f)
        continue
    if v == '': continue
    cmd += [f, str(v)]
print(' '.join(shlex.quote(c) for c in cmd))
