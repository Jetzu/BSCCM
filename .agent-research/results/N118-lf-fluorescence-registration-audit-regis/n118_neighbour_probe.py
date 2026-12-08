import glob, os, numpy as np, pandas as pd, sys
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names, T, c11 = (ns[k] for k in ('L', 'comp', 'members', 'M', 'Y', 'names', 'T', 'c11'))
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
cm = np.load('/hnvme/workspace/v181bb10-bsccm/cellmeta.npz'); py, px = cm['pos_y'], cm['pos_x']
SL, FV = Lm.B.SLIDE.astype(np.int64), Lm.B.FOV.astype(np.int64)
print('split of a FOV mixed?', pd.DataFrame(dict(f=SL*100000+FV, s=T['split'])).groupby('f').s.nunique().value_counts().to_dict())
for d in ('b10',):
    m, G = members(d); print(d, 'n eval', len(G), 'splits', np.unique(T['split'][G], return_counts=True))
from scipy.spatial import cKDTree
out = []
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    A = np.mean(base + b + [lc] + lp, 0)
    fk = SL[G] * 100000 + FV[G]
    allf = SL * 100000 + FV; inf = np.isin(allf, np.unique(fk)); print(d, 'cells in eval FOVs', inf.sum(), 'in G', len(G))
    # neighbour features: count within radius, and distance-weighted neighbour predictions
    NB = np.zeros((len(G), 3)); NP = np.zeros_like(A); dmin = np.full(len(G), 999.)
    for f in np.unique(fk):
        ii = np.where(fk == f)[0]; xy = np.c_[py[G[ii]], px[G[ii]]]
        if len(ii) < 2: continue
        D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); np.fill_diagonal(D, 1e9)
        dmin[ii] = D.min(1)
        NB[ii, 0] = (D < 40).sum(1); NB[ii, 1] = (D < 64).sum(1); NB[ii, 2] = (D < 90).sum(1)
        K = np.clip((90 - D) / 50, 0, 1)   # ~ overlap of a neighbour body (r~25) with the 64-px label circle
        NP[ii] = K @ A[ii]
    print(d, 'frac cells with neighbour <40/<64/<90 px:', (NB > 0).mean(0).round(3), 'median nn dist', np.median(dmin).round(1))
    for j in c11:
        k = M[G, j]; y = Y[G[k], j]; p = A[k, j]; q = NP[k, j]; has = NB[k, 2] > 0
        r = lambda a, b_: np.corrcoef(a, b_)[0, 1]
        res = y - np.polyval(np.polyfit(p, y, 1), p)
        X = np.c_[p, q, NB[k, 2], np.ones(k.sum())]; w = np.linalg.lstsq(X, y, rcond=None)[0]
        out.append(dict(dir=d, target=names[j], n=int(k.sum()), frac_nb90=has.mean(), r_iso=r(p[~has], y[~has]) if (~has).sum() > 50 else np.nan,
                        r_nb=r(p[has], y[has]), r_all=r(p, y), rres_nbpred=r(res, q), rres_count=r(res, NB[k, 2]), r_oracle_lin=r(X @ w, y), w_nb=w[1]))
o = pd.DataFrame(out); print(o.round(3).to_string(index=False))
print(o.groupby('dir')[['r_all', 'r_oracle_lin']].mean().round(4))
o.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'n118_neighbour_probe.csv'), index=False)
