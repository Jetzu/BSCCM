"""Follow-up to n119_lymph_probe.py: source CV with folds grouped by (slide, FOV) instead of random cells; plus the share of the
source within-lymph label variance that is between-FOV, and how much of the frozen-feature prediction is between-FOV."""
import numpy as np, pandas as pd, os
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__))
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); names = [str(n) for n in T['names']]; Yall, Mall = T['Y'], T['mask']
gi = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; r_ = lambda a, b: np.corrcoef(a, b)[0, 1]
FK = T['slide'].astype(np.int64) * 100000 + T['fov'].astype(np.int64)
def fov_share(v, g): s = pd.Series(v).groupby(g).transform('mean').values; return ((s - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
def cv(Z, y, f, lam):
    pr = np.empty(len(y))
    for k in range(5):
        tr, te = f != k, f == k; zm, ym = Z[tr].mean(0), y[tr].mean(); A = (Z[tr] - zm).T @ (Z[tr] - zm) + lam * tr.sum() / 100 * np.eye(Z.shape[1])
        w = np.linalg.solve(A, (Z[tr] - zm).T @ (y[tr] - ym)); pr[te] = (Z[te] - zm) @ w + ym
    return pr
out = []
for d in ('b10', 'b01'):
    z = np.load(f'{W}/runs/n051_v10_base_{d}/features.npz'); H, P, G, ev = z['H'].astype(np.float32), z['P'], z['G'], z['is_eval'].astype(bool)
    lym = np.argmax(P[:, gi], 1) == 0
    for t in ('single:HLA-DR', 'single:CD19', 'single:CD3', 'single:CD123'):
        j = names.index(t); s = ~ev & Mall[G, j] & lym; X = H[s]; y = Yall[G[s], j]; g = FK[G[s]]
        Z = (X - X.mean(0)) / (X.std(0) + 1e-6); ug = np.unique(g); fm = dict(zip(np.random.default_rng(0).permutation(ug), np.arange(len(ug)) % 5))
        fg = np.array([fm[x] for x in g]); fr = np.random.default_rng(0).integers(0, 5, len(y))
        best = {}
        for name, f in (('random', fr), ('fov_grouped', fg)):
            rs = {lam: r_(cv(Z, y, f, lam), y) for lam in (1, 10, 100, 1000)}; lam = max(rs, key=rs.get); best[name] = (rs[lam], cv(Z, y, f, lam))
        pr = best['fov_grouped'][1]; cen = lambda v: v - pd.Series(v).groupby(g).transform('mean').values
        e = ev & Mall[G, j] & lym; ge = FK[G[e]]; ye = Yall[G[e], j]; cene = lambda v: v - pd.Series(v).groupby(ge).transform('mean').values
        out.append(dict(direction=d, target=t, n=int(s.sum()), n_fov=len(ug), src_label_fov_share=fov_share(y, g), src_cv_r_random=best['random'][0],
                        src_cv_r_fov_grouped=best['fov_grouped'][0], src_within_fov_r_grouped=r_(cen(pr), cen(y)),
                        test_label_fov_share=fov_share(ye, ge), test_r_own_head=r_(P[e, j], ye), test_within_fov_r_own_head=r_(cene(P[e, j]), cene(ye))))
        print(out[-1], flush=True)
o = pd.DataFrame(out); o.round(4).to_csv(f'{HERE}/n119_lymph_probe_grouped.csv', index=False); print(o.round(3).to_string(index=False))
