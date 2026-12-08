"""Paired field bootstrap of GOAL deltas vs E8 (gate 6547a227 XF4/XF5). For each set S: delta = GOAL(S) - GOAL(E8), where S is an
equal-weight mean of E8's 8 members plus extra runs. Resampling: test fields with replacement (cells weighted by draw count), the
same weights for E8 and S (paired), independently per direction; GOAL delta = mean of the two direction deltas. 2000 resamples, seed 0 (b10) / 1 (b01).
usage: ens_boot.py OUT.csv NAME=run1+run2 [NAME=...]   (run names without the _b10/_b01 suffix)"""
import glob, sys, numpy as np, pandas as pd
P85 = '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py'
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, members, M, Y, c11, score = ns['L'], ns['members'], ns['M'], ns['Y'], ns['c11'], ns['score']
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
out, specs = sys.argv[1], [a.split('=') for a in sys.argv[2:]]
NB = 2000


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; y = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = y - (ww * y).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


rows, deltas = [], {n: np.zeros(NB) for n, _ in specs}
for d in ('b10', 'b01'):
    m, G = members(d); E8 = np.mean(list(m.values()), 0)
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64); uf, inv = np.unique(fk, return_inverse=True)
    rng = np.random.default_rng({'b10': 0, 'b01': 1}[d]); W = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    base, bb = score(E8, G)[0], wr(E8, G, W)
    for n, runs in specs:
        extra = []
        for r in runs.split('+'):
            z = L(r, d); assert np.array_equal(z['G'], G), r; extra.append(z['P'])
        S = np.mean(list(m.values()) + extra, 0); g = score(S, G)[0]
        deltas[n] += (wr(S, G, W) - bb) / 2
        rows.append(dict(set=n, direction=d, GOAL_E8=base, GOAL_set=g, delta=g - base))
df = pd.DataFrame(rows); summ = df.groupby('set', sort=False).agg(GOAL_E8=('GOAL_E8', 'mean'), GOAL_set=('GOAL_set', 'mean'), delta=('delta', 'mean')).reset_index()
summ['boot_sd'] = [deltas[n].std() for n in summ.set]; summ['ci_lo'] = [np.quantile(deltas[n], .025) for n in summ.set]
summ['ci_hi'] = [np.quantile(deltas[n], .975) for n in summ.set]
summ.to_csv(out, index=False); print(summ.to_string(index=False, float_format=lambda v: f'{v:.5f}'))
