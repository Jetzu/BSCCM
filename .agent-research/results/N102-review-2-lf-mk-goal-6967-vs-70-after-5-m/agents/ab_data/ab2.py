"""N102 AB check 2: member weighting fitted in ONE direction (on that direction's eval labels), applied to the OTHER direction.
DESCRIPTIVE cross-direction check (weights for b01 come from draw-0 labels + b10 members, which were trained on draw-1 labels)."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
W = '/hnvme/workspace/v181bb10-bsccm'
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); Y, M = T['Y'], T['mask']; names = [str(n) for n in T['names']]
c11 = [j for j, n in enumerate(names[:12]) if 'CD123/HLA' not in n]
K8 = ['n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland', 'comp_base', 'comp_z2', 'comp_cyto', 'cnxs_plain', 'cnxs_comp']
X4 = ['n099_student', 'n100_fb', 'n101_morph', 'n051_ctrl']
pool = {d: dict(np.load(f'/tmp/n102_ab/pool_{d}.npz')) for d in ('b10', 'b01')}
def r_of(P, d, j):
    G = pool[d]['G']; k = M[G, j]; return np.corrcoef(P[k], Y[G[k], j])[0, 1]
def colstack(d, keys, j):
    G = pool[d]['G']; k = M[G, j]; Xm = np.stack([pool[d][x][k, j] for x in keys], 1); return Xm, Y[G[k], j]
def fit_w(d, keys, j, how):
    Xm, y = colstack(d, keys, j)
    if how == 'nnls':
        A = np.c_[Xm - Xm.mean(0), np.zeros(len(y))][:, :-1]; w, _ = nnls(A, y - y.mean()); w = w / max(w.sum(), 1e-9)
    elif how == 'best1':
        w = np.zeros(len(keys)); w[np.argmax([np.corrcoef(Xm[:, i], y)[0, 1] for i in range(len(keys))])] = 1
    elif how == 'top3':
        rs = [np.corrcoef(Xm[:, i], y)[0, 1] for i in range(len(keys))]; w = np.zeros(len(keys)); w[np.argsort(rs)[-3:]] = 1 / 3
    return w
def apply(d, keys, j, w):
    return r_of(sum(wi * pool[d][x][:, j] for wi, x in zip(w, keys)), d, j)
rows, wrows = [], []
for keys_name, keys in (('E8 members', K8), ('E8+4 new', K8 + X4)):
    for how in ('nnls', 'nnls_shrink50', 'best1', 'top3', 'nnls_shared'):
        g = {}
        for tgt, srcd in (('b10', 'b01'), ('b01', 'b10')):
            rs = []
            if how == 'nnls_shared':  # one weight vector for all 11 targets (stack targets, per-target centring)
                As, ys = [], []
                for j in c11:
                    Xm, y = colstack(srcd, keys, j); s = y.std(); As.append((Xm - Xm.mean(0)) / s); ys.append((y - y.mean()) / s)
                w, _ = nnls(np.concatenate(As), np.concatenate(ys)); w = w / w.sum()
                wrows.append(dict(pool=keys_name, fit_on=srcd, **dict(zip(keys, np.round(w, 3)))))
            for j in c11:
                if how == 'nnls_shared': wj = w
                elif how == 'nnls_shrink50': wj = .5 * fit_w(srcd, keys, j, 'nnls') + .5 * np.r_[np.ones(8) / 8, np.zeros(len(keys) - 8)]
                else: wj = fit_w(srcd, keys, j, how)
                rs.append(apply(tgt, keys, j, wj))
            g[tgt] = np.mean(rs)
        rows.append(dict(pool=keys_name, weighting=how, b10=g['b10'], b01=g['b01'], GOAL=(g['b10'] + g['b01']) / 2))
# references: equal E8 and the in-sample (same-direction) NNLS oracle
for keys_name, keys in (('E8 members', K8), ('E8+4 new', K8 + X4)):
    g = {d: np.mean([apply(d, keys, j, fit_w(d, keys, j, 'nnls')) for j in c11]) for d in ('b10', 'b01')}
    rows.append(dict(pool=keys_name, weighting='nnls IN-SAMPLE oracle (test labels, not a result)', b10=g['b10'], b01=g['b01'], GOAL=(g['b10'] + g['b01']) / 2))
g = {d: np.mean([apply(d, K8, j, np.ones(8) / 8) for j in c11]) for d in ('b10', 'b01')}
rows.insert(0, dict(pool='E8 members', weighting='equal (E8 record)', b10=g['b10'], b01=g['b01'], GOAL=(g['b10'] + g['b01']) / 2))
df = pd.DataFrame(rows); df.to_csv('/tmp/n102_ab/ab_crossdir_weights.csv', index=False, float_format='%.5f'); print(df.round(4).to_string(index=False))
pd.DataFrame(wrows).to_csv('/tmp/n102_ab/ab_crossdir_shared_weights.csv', index=False); print(pd.DataFrame(wrows).to_string(index=False))
# per-target best member agreement across directions
agree = []
for j in c11:
    b = {d: K8 + X4 for d in ('b10', 'b01')}
    best = {d: (K8 + X4)[int(np.argmax([r_of(pool[d][x][:, j], d, j) for x in K8 + X4]))] for d in ('b10', 'b01')}
    agree.append(dict(target=names[j], best_b10=best['b10'], best_b01=best['b01'], same=best['b10'] == best['b01']))
ag = pd.DataFrame(agree); ag.to_csv('/tmp/n102_ab/ab_best_member_agreement.csv', index=False); print(ag.to_string(index=False))
