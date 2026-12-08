"""N122 landed HF check (gate 37d5b52f XF4): download every file n122_export_hf.py released and compare it with its source on /hnvme.
- weights/encoder/projector .safetensors: same key set and torch.equal per tensor vs the fp32 state dict rebuilt from the run's ckpt.pt /
  encoder_final.pt (the export's clean());
- config.json: parsed JSON equal to the dict the export builds (round-tripped through json with default=str);
- eval_preds.npz, result.json: sha256 equal to the source file;
- predictions tar: member set == every PRED-named file under runs/, and sha256 of each member == the source file.
Writes n122_hf_check.csv (one row per HF file, with HF size) and exits 1 on any mismatch. Downloads go to a temp dir on /hnvme (deleted).
usage: HF_TOKEN_PATH=... python3 -I n122_hf_check.py"""
import os, sys, json, csv, glob, shutil, tarfile, hashlib, importlib.util, torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = 'Jetzu77/BSCCM'; TMP = '/hnvme/workspace/v181bb10-bsccm/hf_check_tmp'
spec = importlib.util.spec_from_file_location('n122_export_hf', f'{HERE}/n122_export_hf.py'); E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)   # the export's own name maps (single source of truth); its __main__ block does not run
RUNS, FT, SSL, PRED, clean = E.RUNS, E.FT, E.SSL, E.PRED, E.clean
api = HfApi(); remote = {f.path: f.size for f in api.list_repo_tree(REPO, recursive=True) if getattr(f, 'size', None) is not None}
os.makedirs(TMP, exist_ok=True); rows = []


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def get(p): return hf_hub_download(REPO, p, cache_dir=TMP)
def same_sd(a, b): return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
def jload(d): return json.loads(json.dumps(d, default=str))
def rec(path, ok, how): rows.append(dict(path=path, hf_size=remote.get(path), ok=bool(ok), check=how)); print(path, ok, how, flush=True)


for name, run in FT.items():
    for d, lab in (('b10', 'draw1_to_draw0'), ('b01', 'draw0_to_draw1')):
        r, base = f'{RUNS}/{run}_{d}', f'{name}/{lab}'; s = torch.load(f'{r}/ckpt.pt', map_location='cpu', weights_only=False)
        p = get(f'{base}/weights.safetensors'); rec(f'{base}/weights.safetensors', same_sd(load_file(p), clean(s['m'])), 'tensors == ckpt.pt[m]'); os.remove(os.path.realpath(p))
        cfg = jload(dict(source_run=f'{run}_{d}', epochs_done=s.get('ep'), train_config=s.get('cfg'), final_log=(s.get('log') or [None])[-1]))
        rec(f'{base}/config.json', json.load(open(get(f'{base}/config.json'))) == cfg, 'json == rebuilt config')
        for f in ('eval_preds.npz', 'result.json'): rec(f'{base}/{f}', sha(get(f'{base}/{f}')) == sha(f'{r}/{f}'), 'sha256 == source')
        del s
for name, run in SSL.items():
    r = f'{RUNS}/{run}'; c = torch.load(f'{r}/ckpt.pt', map_location='cpu', weights_only=False) if os.path.exists(f'{r}/ckpt.pt') else {}
    p = get(f'{name}/encoder.safetensors'); rec(f'{name}/encoder.safetensors', same_sd(load_file(p), clean(torch.load(f'{r}/encoder_final.pt', map_location='cpu', weights_only=True))), 'tensors == encoder_final.pt'); os.remove(os.path.realpath(p))
    if 'projector' in c: rec(f'{name}/projector.safetensors', same_sd(load_file(get(f'{name}/projector.safetensors')), clean(c['projector'])), 'tensors == ckpt.pt[projector]')
    cfg = dict(source_run=run)
    if c: cfg.update(config=c.get('config'), epoch=c.get('epoch'))
    rec(f'{name}/config.json', json.load(open(get(f'{name}/config.json'))) == jload(cfg), 'json == rebuilt config'); del c
tp = 'predictions/all_runs_predictions_2026-12-08.tar'; want = {os.path.relpath(p, RUNS) for p in glob.glob(f'{RUNS}/**/*', recursive=True) if os.path.isfile(p) and os.path.basename(p) in PRED}
with tarfile.open(get(tp), 'r:') as t:
    got = {}; [got.__setitem__(x.name, hashlib.sha256(t.extractfile(x).read()).hexdigest()) for x in t if x.isreg()]
bad = [m for m in want if got.get(m) != sha(f'{RUNS}/{m}')]
rec(tp, set(got) == want and not bad, f'members {len(got)} == source {len(want)}, sha256 per member, {len(bad)} differ')
shutil.rmtree(TMP, ignore_errors=True)
new = sorted(p for p in remote if p.startswith(tuple(list(FT) + list(SSL) + ['predictions/'])))
rec('ALL_NEW_PATHS', set(new) == {r['path'] for r in rows}, f'{len(new)} new HF paths == {len(rows)} checked')
with open(f'{HERE}/n122_hf_check.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['path', 'hf_size', 'ok', 'check']); w.writeheader(); w.writerows(rows)
n_bad = sum(not r['ok'] for r in rows); print('ALL PASS' if not n_bad else f'FAIL {n_bad}'); sys.exit(1 if n_bad else 0)
