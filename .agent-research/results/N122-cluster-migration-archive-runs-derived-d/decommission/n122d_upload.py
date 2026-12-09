"""N122 decommission step 2 (user 2026-12-08: delete BSCCM from Helma; everything non-reproducible must be on GitHub/HF).
Stages and uploads to HF Jetzu77/BSCCM (private):
  ssl_encoders/other_runs/<run>/  the 13 SSL/AE encoders not yet released (weights-only, same format as n122_export_hf.ssl)
  derived/bsccm_derived_2026-12-08.tar  every workspace top-level derived file (labels targets_*.npz incl. v10, normalisation,
      metadata, backgrounds, indexes, README) EXCEPT BSCCM.zarr.zip (public Dryad release) and fluor_aux64.npy (scripts/pack_fluor_aux.py)
  records/bsccm_records_2026-12-08.tar  built by n122d_records.sh
then downloads every uploaded file again and verifies it against its SOURCE: encoder tensors == source state dicts; every member of
both tars sha256-equal to its source file and the member sets complete. Writes n122d_upload_check.csv; exits 1 on any mismatch.
usage: HF_TOKEN_PATH=... python3 -I n122d_upload.py"""
import os, sys, csv, glob, json, shutil, tarfile, hashlib, importlib.util, torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = 'Jetzu77/BSCCM'
W = '/hnvme/workspace/v181bb10-bsccm'; H = '/home/hpc/v181bb/v181bb10'; ST = f'{W}/hf_stage_n122d'; TMP = f'{W}/hf_check_tmp_n122d'
spec = importlib.util.spec_from_file_location('e', os.path.join(os.path.dirname(HERE), 'n122_export_hf.py'))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
OTHER = ['n007_ssl_aug', 'n007_ssl_xillum', 'n078_ssl_cnxs_60_ex1', 'n078_ssl_r50_160_ex0', 'n078_ssl_r50_160_ex1', 'n091_dino_r50_ex0',
         'n091_dino_r50_ex1'] + [f'n087/ae{k}_{d}' for k in (16, 64, 256) for d in ('b01', 'b10')]
DERIVED = sorted(e for e in os.listdir(W) if os.path.isfile(f'{W}/{e}') and not os.path.islink(f'{W}/{e}')
                 and e not in ('BSCCM.zarr.zip', 'fluor_aux64.npy') and not e.endswith('.out'))
REC = f'{ST}/records/bsccm_records_2026-12-08.tar'; DER = f'{ST}/derived/bsccm_derived_2026-12-08.tar'


def sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def fsha(p):
    with open(p, 'rb') as f: return sha(f)


def rec_src(member):   # inverse of n122d_records.sh --transform
    return ('/' + member.replace('home/', 'home/hpc/v181bb/v181bb10/', 1)) if member.startswith('home/') else \
        ('/' + member.replace('workspace/', 'hnvme/workspace/v181bb10-bsccm/', 1))


assert os.path.exists(REC), 'run n122d_records.sh first'
for run in OTHER:   # stage encoders (complete dirs only, .part -> rename inside E.ssl)
    d = f'{ST}/ssl_encoders/other_runs/{run.replace("/", "_")}'
    if not os.path.isdir(d): os.makedirs(os.path.dirname(d), exist_ok=True); E.ssl(d, run); print('staged', run, flush=True)
if not os.path.exists(DER):
    os.makedirs(os.path.dirname(DER), exist_ok=True)
    with tarfile.open(DER + '.part', 'w') as t:
        for e in DERIVED: t.add(f'{W}/{e}', arcname=e)
    os.replace(DER + '.part', DER); print('staged derived', len(DERIVED), 'files', flush=True)
api = HfApi()
api.upload_folder(folder_path=ST, repo_id=REPO, commit_message='N122 decommission: remaining SSL/AE encoders, derived labels/metadata, records bundle')
print('uploaded', flush=True)
rows = []; os.makedirs(TMP, exist_ok=True)
def add(path, ok, how): rows.append(dict(path=path, ok=bool(ok), check=how)); print(path, ok, how, flush=True)
def get(p): return hf_hub_download(REPO, p, cache_dir=TMP)
for run in OTHER:
    base, r = f'ssl_encoders/other_runs/{run.replace("/", "_")}', f'{E.RUNS}/{run}'
    add(f'{base}/encoder.safetensors', all(torch.equal(a, b) for a, b in [(load_file(get(f'{base}/encoder.safetensors'))[k], v) for k, v in
        E.clean(torch.load(f'{r}/encoder_final.pt', map_location='cpu', weights_only=True)).items()]) and
        load_file(get(f'{base}/encoder.safetensors')).keys() == E.clean(torch.load(f'{r}/encoder_final.pt', map_location='cpu', weights_only=True)).keys(),
        'tensors == encoder_final.pt')
    c = torch.load(f'{r}/ckpt.pt', map_location='cpu', weights_only=False) if os.path.exists(f'{r}/ckpt.pt') else {}
    if isinstance(c, dict) and 'projector' in c:
        P, S = load_file(get(f'{base}/projector.safetensors')), E.clean(c['projector'])
        add(f'{base}/projector.safetensors', P.keys() == S.keys() and all(torch.equal(P[k], S[k]) for k in S), 'tensors == ckpt.pt[projector]')
    add(f'{base}/config.json', json.load(open(get(f'{base}/config.json')))['source_run'] == run, 'source_run')
for p, srcfn, want in (('records/bsccm_records_2026-12-08.tar', rec_src, None), ('derived/bsccm_derived_2026-12-08.tar', lambda m: f'{W}/{m}', set(DERIVED))):
    with tarfile.open(get(p), 'r:') as t:
        got = {x.name: sha(t.extractfile(x)) for x in t if x.isreg()}
    if want is None:   # records: the complete member set = n122d_records.sh's file list after its --transform
        want = {l.strip().replace('home/hpc/v181bb/v181bb10/', 'home/', 1).replace('hnvme/workspace/v181bb10-bsccm/', 'workspace/', 1)
                for l in open(f'{ST}/filelist.txt') if l.strip()}
    bad = [m for m in want if got.get(m) != fsha(srcfn(m))]
    add(p, set(got) == want and not bad, f'{len(got)} members, sha256 == source, {len(bad)} differ')
    os.remove(os.path.realpath(get(p)))
shutil.rmtree(TMP, ignore_errors=True)
with open(f'{HERE}/n122d_upload_check.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['path', 'ok', 'check']); w.writeheader(); w.writerows(rows)
n_bad = sum(not r['ok'] for r in rows); print('ALL PASS' if not n_bad else f'FAIL {n_bad}'); sys.exit(1 if n_bad else 0)
