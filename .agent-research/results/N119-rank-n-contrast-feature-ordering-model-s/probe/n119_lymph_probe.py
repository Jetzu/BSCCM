"""N119 side diagnostic (descriptive, not a GOAL claim): is within-lymphocyte marker information present in frozen pooled features but
underused by the regression head? Features: n051_v10_base_<d>/features.npz (ResNet-50, v10). Lineage gate = argmax of the model's own
predicted (grp:CD3/CD19/CD56, grp:CD16, single:CD14) (label-free). Per target: ridge on SOURCE (training-row) gated-lymph cells, alpha by
5-fold CV on source; scored within TEST gated-lymph cells vs (a) the model's own head and (b) a ridge fitted on ALL source cells."""
import numpy as np, pandas as pd, os
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__))
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); names = [str(n) for n in T['names']]; Yall, Mall = T['Y'], T['mask']
gi = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]
TG = ['single:HLA-DR', 'single:CD19', 'single:CD3', 'single:CD56', 'single:CD45', 'single:CD16', 'single:CD123', 'grp:CD3/CD19/CD56', 'grp:CD45']
r_ = lambda a, b: np.corrcoef(a, b)[0, 1]


def ridge_fit(X, y, alphas=(1e-1, 1, 10, 100, 1000), seed=0):
    n = len(y); f = np.random.default_rng(seed).integers(0, 5, n); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
    def solve(Z, y, lam):
        zm, ym = Z.mean(0), y.mean(); A = (Z - zm).T @ (Z - zm) + lam * np.eye(Z.shape[1]); w = np.linalg.solve(A, (Z - zm).T @ (y - ym)); return w, ym - zm @ w
    cv = []
    for al in alphas:
        pr = np.empty(n)
        for k in range(5): w, b = solve(Z[f != k], y[f != k], al * (f != k).sum() / 100); pr[f == k] = Z[f == k] @ w + b
        cv.append(r_(pr, y))
    al = alphas[int(np.argmax(cv))]; w, b = solve(Z, y, al * n / 100); return lambda X_: ((X_ - mu) / sd) @ w + b, al, max(cv)


out = []
for d in ('b10', 'b01'):
    z = np.load(f'{W}/runs/n051_v10_base_{d}/features.npz'); H, P, G, ev = z['H'].astype(np.float32), z['P'], z['G'], z['is_eval'].astype(bool)
    lym = np.argmax(P[:, gi], 1) == 0
    for t in TG:
        j = names.index(t); m = Mall[G, j]
        s_l, s_a, e_l = ~ev & m & lym, ~ev & m, ev & m & lym
        if s_l.sum() < 200 or e_l.sum() < 50: continue
        fl, al, cvl = ridge_fit(H[s_l], Yall[G[s_l], j]); sub = np.where(s_a)[0]
        sub = sub if len(sub) <= 60000 else np.random.default_rng(1).choice(sub, 60000, replace=False)
        fa, aa, _ = ridge_fit(H[sub], Yall[G[sub], j]); y = Yall[G[e_l], j]
        out.append(dict(direction=d, target=t, n_src_lymph=int(s_l.sum()), n_test_lymph=int(e_l.sum()), src_cv_r_lymph_probe=cvl,
                        test_r_own_head=r_(P[e_l, j], y), test_r_allcell_ridge=r_(fa(H[e_l]), y), test_r_lymph_probe=r_(fl(H[e_l]), y)))
        print(out[-1], flush=True)
o = pd.DataFrame(out); o.round(4).to_csv(f'{HERE}/n119_lymph_probe.csv', index=False); print(o.round(3).to_string(index=False))
