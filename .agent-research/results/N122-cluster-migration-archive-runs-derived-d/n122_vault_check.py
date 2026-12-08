"""N122 independent vault check (gate 37d5b52f XF1/AF2): for every archive group, the expected member set is recomputed from the SAME
source selection as n122_vault_archive.sh / _extra.sh (never from the tar itself). Source manifest = every regular file (size + sha256)
and every symlink (target) below those members; tar manifest = every member read with tarfile (regular: size + sha256 of the stored
bytes; hard link: resolved to its target's entry; symlink: link target). PASS needs identical path sets and identical entries.
Writes n122_vault_check.csv (one row per group) and exits 1 on any mismatch.
usage: python3 -I n122_vault_check.py [N_WORKERS]"""
import os, sys, re, csv, tarfile, hashlib
from multiprocessing import Pool
S = '/hnvme/workspace/v181bb10-bsccm'; V = '/home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'n122_vault_check.csv')


def groups():
    runs = sorted(os.listdir(f'{S}/runs')); g = {}
    g['derived'] = sorted(e for e in os.listdir(S) if not os.path.isdir(f'{S}/{e}') and e != 'BSCCM.zarr.zip')   # ls -p | grep -v /
    for d in ['n11', 'n10', 'n09', 'n08', 'n07', 'n06', 'n05', 'n04', 'n03', 'n02', 'n01', 'n00']:
        g[f'runs_{d}x'] = [f'runs/{r}' for r in runs if re.match(rf'^{d}[0-9]', r)]
    g['runs_misc'] = [f'runs/{r}' for r in runs if not re.match(r'^n[0-9]{3}', r)]
    g['env'], g['external'], g['models'] = ['env'], ['external'], ['models']
    g['misc_dirs'] = ['agent-research-large', 'emb', 'logs', 'scripts', 'wandb']
    return g


def sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def src_manifest(members):
    m = {}
    def add(p):
        if os.path.islink(p): m[p] = ('link', os.readlink(p))
        elif os.path.isfile(p):
            with open(p, 'rb') as f: m[p] = ('file', os.path.getsize(p), sha(f))
    for top in members:
        add(top) if not os.path.isdir(top) or os.path.islink(top) else None
        if os.path.isdir(top) and not os.path.islink(top):
            for r, ds, fs in os.walk(top):
                for n in fs + [d for d in ds if os.path.islink(os.path.join(r, d))]: add(os.path.join(r, n))
    return m


def tar_manifest(path):
    m, hard = {}, []
    with tarfile.open(path, 'r:') as t:
        for x in t:
            if x.isreg(): m[x.name] = ('file', x.size, sha(t.extractfile(x)))
            elif x.issym(): m[x.name] = ('link', x.linkname)
            elif x.islnk(): hard.append((x.name, x.linkname))
    for n, tgt in hard: m[n] = m[tgt]
    return m


def check(item):
    name, members = item; os.chdir(S); tp = f'{V}/{name}.tar'
    if not os.path.exists(tp): return dict(group=name, status='FAIL', detail='tar missing')
    s, a = src_manifest(members), tar_manifest(tp)
    miss, extra = sorted(set(s) - set(a)), sorted(set(a) - set(s)); diff = sorted(p for p in set(s) & set(a) if s[p] != a[p])
    nf = sum(v[0] == 'file' for v in s.values()); nb = sum(v[1] for v in s.values() if v[0] == 'file'); nl = len(s) - nf
    ok = not (miss or extra or diff)
    return dict(group=name, status='PASS' if ok else 'FAIL', files=nf, bytes=nb, symlinks=nl, missing_in_tar=len(miss), extra_in_tar=len(extra),
                differing=len(diff), detail='; '.join((miss + extra + diff)[:5]))


if __name__ == '__main__':
    g = groups(); assert all(g.values()), {k: v for k, v in g.items() if not v}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: rows = p.map(check, sorted(g.items(), key=lambda kv: kv[0]), chunksize=1)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['group', 'status', 'files', 'bytes', 'symlinks', 'missing_in_tar', 'extra_in_tar', 'differing', 'detail'])
        w.writeheader(); w.writerows(rows)
    for r in rows: print(r, flush=True)
    bad = [r['group'] for r in rows if r['status'] != 'PASS']; print('ALL PASS' if not bad else f'FAIL: {bad}'); sys.exit(1 if bad else 0)
