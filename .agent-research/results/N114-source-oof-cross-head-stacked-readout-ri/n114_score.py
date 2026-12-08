"""N114 PRE-REGISTERED scorer (item Plan 2026-12-08 12:20:04 CET; written before any N114 run finished).
Stacker per GOAL target j: ridge of the label on all K head outputs (standardised with SOURCE OOF statistics) + intercept, fitted on the
held-out SOURCE split-2 rows of n114_cnxl_plain_s0_ho2_<d> (oof_preds.npz) labelled for j; alpha from {1e-2,1e-1,1,10,100} x n_j by
5-fold FOV-grouped CV on those rows (source only). Applied to a test prediction matrix P: p'_j = stacker_j(P).
PRIMARY: GOAL(E12 stacked) > .7021. Kill: GOAL(single stacked) - GOAL(single raw) <= +.002 AND GOAL(E12 stacked) <= GOAL(E12).
Secondary: all-19 stacked; stacker on HLA-DR, grp:CD45, CD19, CD56, CD123 only; per target; paired field-bootstrap CIs vs E12.
Provenance: ho2 runs complete (result.json), args == n110_cnxl_plain_s0_<d> except out/holdout_split, holdout_split == 2; OOF rows are
source-draw split-2 rows, disjoint from the evaluation rows, and complete (every source split-2 row with a label or class)."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_, T = (ns[k] for k in ('L', 'comp', 'members', 'score', 'M', 'Y', 'c11', 'names', 'W', 'T'))
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; EX = {'b10': 0, 'b01': 1}; SRC = {'b10': 1, 'b01': 0}; NB = 2000
SUB = ['single:HLA-DR', 'grp:CD45', 'single:CD19', 'single:CD56', 'single:CD123']; ALPHAS = (1e-2, 1e-1, 1, 10, 100)
fkey = lambda G: Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64)


def check(d):
    run = f'n114_cnxl_plain_s0_ho2_{d}'
    assert os.path.exists(R + run + '/result.json') and os.path.exists(R + run + '/oof_preds.npz'), (run, 'incomplete')
    a = json.load(open(R + run + '/result.json'))['args']; t = json.load(open(R + f'n110_cnxl_plain_s0_{d}/result.json'))['args']
    assert int(a['holdout_split']) == 2, run
    diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'holdout_split'}
    assert all(a.get(k) in (None, '', 0, 0.0, -1, '3') for k in diff if k not in t), (run, sorted(diff))   # new options at default only
    assert not (diff & set(t)), (run, sorted(diff & set(t)))
    o = np.load(R + run + '/oof_preds.npz'); Go, Po = o['G'], o['P']; ev = L(run[:-4], d)['G']
    has = (T['mask'].any(1) | (T['cls3'] >= 0)) & (T['hist_row'] < 0)
    want = np.where((T['batch'] == SRC[d]) & (T['split'] == 2) & has)[0]
    assert np.array_equal(np.sort(Go), want), (run, 'OOF rows != source split-2 rows')
    assert not np.isin(Go, ev).any() and (T['batch'][ev] == EX[d]).all() and (T['batch'][Go] == SRC[d]).all()
    return Po, Go


def fit_ridge(X, y, groups, j):
    mu, sd = X.mean(0), X.std(0) + 1e-8; Z = (X - mu) / sd; n = len(y)
    ug = np.unique(groups); fold = {g: i % 5 for i, g in enumerate(np.random.default_rng(0).permutation(ug))}; f = np.array([fold[g] for g in groups])
    def solve(Z, y, lam):
        zm, ym = Z.mean(0), y.mean(); A = (Z - zm).T @ (Z - zm) + lam * np.eye(Z.shape[1]); w = np.linalg.solve(A, (Z - zm).T @ (y - ym)); return w, ym - zm @ w
    cv = []
    for al in ALPHAS:
        pr = np.empty(n)
        for k in range(5):
            tr, te = f != k, f == k; w, b = solve(Z[tr], y[tr], al * tr.sum()); pr[te] = Z[te] @ w + b
        cv.append(np.corrcoef(pr, y)[0, 1])
    assert np.isfinite(cv).all(), ('non-finite CV r', cv)   # gate AF3
    al = ALPHAS[int(np.argmax(cv))]; w, b = solve(Z, y, al * n)
    return dict(mu=mu, sd=sd, w=w, b=b, alpha=al, cv_r=max(cv), own_r=np.corrcoef(X[:, j], y)[0, 1])


def apply(stk, P, only=None):
    Q = P.copy()
    for j, s in stk.items():
        if only is None or names[j] in only: Q[:, j] = ((P - s['mu']) / s['sd']) @ s['w'] + s['b']
    return Q


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


rows, coefs, boot, per_t = [], [], {}, []
for d in EX:
    Po, Go = check(d); stk = {}
    for j in c11:
        k = M[Go, j]
        stk[j] = fit_ridge(Po[k], Y[Go[k], j], fkey(Go[k]), j)
        coefs.append(dict(direction=d, target=names[j], n=int(k.sum()), alpha=stk[j]['alpha'], cv_r=stk[j]['cv_r'], own_head_r=stk[j]['own_r'],
                          **{f'w_{names[i]}': stk[j]['w'][i] for i in range(len(names))}))
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    single = L(f'n114_cnxl_plain_s0_ho2', d); assert np.array_equal(single['G'], G)
    E12 = np.mean(base + b + [np.mean(lp[:2], 0), lc], 0); A19 = np.mean(base + b + [lc] + lp, 0)
    sets = {'E12': E12, 'E12 stacked (PRIMARY)': apply(stk, E12), 'E12 stacked, 5 weak targets only': apply(stk, E12, SUB),
            'all-19': A19, 'all-19 stacked': apply(stk, A19), 'single ho2 raw': single['P'], 'single ho2 stacked': apply(stk, single['P'])}
    fk = fkey(G); uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e12b = wr(E12, G, Wb)
    for k_, P in sets.items():
        rows.append(dict(set=k_, direction=d, GOAL=score(P, G)[0]))
        boot[k_] = boot.get(k_, 0) + (wr(P, G, Wb) - e12b) / 2
        for j in c11: per_t.append(dict(set=k_, direction=d, target=names[j], r=np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1]))
df = pd.DataFrame(rows); s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False); s['GOAL'] = s[['b10', 'b01']].mean(1)
assert np.isfinite(s.GOAL).all()
s['delta_vs_E12'] = s.GOAL - s.loc['E12', 'GOAL']
s['ci_lo_vs_E12'] = [np.quantile(boot[k], .025) for k in s.index]; s['ci_hi_vs_E12'] = [np.quantile(boot[k], .975) for k in s.index]
assert np.isfinite(s.values).all(), 'non-finite score or CI'   # gate AF3
s.round(5).to_csv(f'{HERE}/n114_scores.csv'); pd.DataFrame(coefs).to_csv(f'{HERE}/n114_stacker_coefs.csv', index=False)
pd.DataFrame(per_t).to_csv(f'{HERE}/n114_per_target.csv', index=False); print(s.round(5).to_string())
p, e12 = s.loc['E12 stacked (PRIMARY)', 'GOAL'], s.loc['E12', 'GOAL']; ds = s.loc['single ho2 stacked', 'GOAL'] - s.loc['single ho2 raw', 'GOAL']
v = 'IMPROVED' if p > .7021 else ('KILL' if (ds <= .002 and p <= e12) else 'FLAT')
print(f'PRIMARY GOAL(E12 stacked) = {p:.5f} (E12 {e12:.5f}); single stacked - raw = {ds:+.5f} -> {v}')
