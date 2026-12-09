"""Origin: cc (Claude Code, 2026-12-09) - E14 composition from N110 n110_score.py / N085 n085_score.py.
Purpose: N130 pre-registered score. E14-wcls0 = E14 with every b01 run replaced by its n130_<run>_wcls0 twin (b10 unchanged).
PRIMARY: GOAL(E14-wcls0) > .7087; kill <= .70325 (E14). Also: new GOAL metric (min / mean over the 8 single markers, per-marker r),
per-member paired b01 GOAL (sign test), paired field-bootstrap CI of the b01 GOAL delta (2000 resamples). Writes n130_*.csv."""
import glob, os, numpy as np, pandas as pd
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]; src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}
exec(compile(src, P85, 'exec'), ns)
W, Y, M, names, score, c11 = ns['W'], ns['Y'], ns['M'], [str(x) for x in ns['names']], ns['score'], ns['c11']
L0 = ns['L']; SWAP = {'on': False}
def Lsw(r, d):
    if SWAP['on'] and d == 'b01':
        p = f'{W}/runs/n130_{r}_wcls0_b01/eval_preds.npz'; assert os.path.exists(p), p; return np.load(p)
    return L0(r, d)
ns['L'] = Lsw                                    # members() / comp() resolve L from this namespace at call time
members, comp = ns['members'], ns['comp']
pair = lambda pre, d: [np.mean([Lsw(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0]]
def e14(d):
    m, G = members(d); mem = dict(m)
    for pre in ('n103_cnxb', 'n110_cnxl', 'n110_cnxb4'):
        a, b = pair(pre, d); mem[pre + '_plain'] = a; mem[pre + '_comp'] = b
    return mem, G
def per_marker(P, G):
    out = {}
    for j, n in enumerate(names):
        if n.startswith('single'):
            k = M[G, j] & np.isfinite(Y[G, j]); out[n] = np.corrcoef(P[k, j], Y[G[k], j])[0, 1]
    return out
rows, pm, mem_rows, P01 = [], [], [], {}
for sw in (False, True):
    SWAP['on'] = sw; tag = 'E14-wcls0' if sw else 'E14'
    for d in ('b10', 'b01'):
        mem, G = e14(d); P = np.mean(list(mem.values()), 0); g, _ = score(P, G)
        rows.append(dict(set=tag, direction=d, GOAL=g)); pm += [dict(set=tag, direction=d, target=k, r=v) for k, v in per_marker(P, G).items()]
        if d == 'b01':
            P01[tag] = (P, G); mem_rows += [dict(set=tag, member=k, GOAL_b01=score(v, G)[0]) for k, v in mem.items()]
assert len(mem_rows) == 28 and np.array_equal(P01['E14'][1], P01['E14-wcls0'][1])
df = pd.DataFrame(rows).pivot_table(index='set', columns='direction', values='GOAL', sort=False); df['GOAL'] = df[['b10', 'b01']].mean(axis=1)
pmd = pd.DataFrame(pm).groupby(['set', 'target']).r.mean().unstack(); pmd['min8'] = pmd.min(axis=1); pmd['mean8'] = pmd.iloc[:, :8].mean(axis=1)
mm = pd.DataFrame(mem_rows).pivot(index='member', columns='set', values='GOAL_b01'); mm['delta'] = mm['E14-wcls0'] - mm['E14']
npos, nm = int((mm.delta > 0).sum()), len(mm); p_sign = sum(comb(nm, k) for k in range(npos, nm + 1)) / 2 ** nm
# paired field bootstrap of the b01 GOAL delta (fields = slide x FOV of the evaluated cells)
P_a, G = P01['E14']; P_b, _ = P01['E14-wcls0']
fk = ns['T']['slide'][G].astype(np.int64) * 100000 + ns['T']['fov'][G].astype(np.int64) if 'T' in ns else None
if fk is None:
    T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); fk = T['slide'][G].astype(np.int64) * 100000 + T['fov'][G].astype(np.int64)
uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(130); boot = []
for _ in range(2000):
    w = np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv]; idx = np.repeat(np.arange(len(G)), w)
    boot.append(score(P_b[idx], G[idx])[0] - score(P_a[idx], G[idx])[0])
lo, hi = np.percentile(boot, [2.5, 97.5]); assert np.isfinite([lo, hi]).all()
df.to_csv(HERE + '/n130_scores.csv'); pmd.to_csv(HERE + '/n130_per_marker.csv'); mm.to_csv(HERE + '/n130_members_b01.csv')
print(df.round(5).to_string()); print(pmd.round(3).T.to_string()); print(mm.round(4).to_string())
print(f'members improved {npos}/{nm} (one-sided sign test p={p_sign:.4f}); b01 GOAL delta CI95 [{lo:+.5f}, {hi:+.5f}] (2000 field resamples)')
p, e = df.loc['E14-wcls0', 'GOAL'], df.loc['E14', 'GOAL']
v = 'IMPROVED (> .7087)' if p > .7087 else ('KILL (<= E14)' if p <= e else 'FLAT (E14 < x <= .7087)')
print(f'PRIMARY GOAL(E14-wcls0) = {p:.5f} vs bar .7087 (E14 {e:.5f}) -> {v}; new metric min8 {pmd.loc["E14-wcls0", "min8"]:.4f} (E14 {pmd.loc["E14", "min8"]:.4f})')
