"""Gate F1 check (agy, 2026-12-08): N118 labels used v10 asinh cofactors on integrated sums (log regime). Spearman (rank) correlations are
invariant to any monotone transform of the label, so they test the per-cell alignment claim of K050 independent of the cofactor.
Pooled and within-FOV (FOV-centred ranks) Spearman of the frozen all-19 ensemble with v10 / registered / reversed labels."""
import glob, numpy as np, pandas as pd, os
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__))
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names = (ns[k] for k in ('L', 'comp', 'members', 'M', 'Y', 'names'))
z = np.load(HERE + '/codex/sample/labels.npz', allow_pickle=True); out = []
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    A = np.mean(base + b + [lc] + lp, 0); pos = {g: i for i, g in enumerate(G)}
    for t in ('single:CD19', 'single:CD56', 'single:HLA-DR', 'single:CD3'):
        j = list(names).index(t); k = list(z['names']).index(t)
        sel = np.where(z['mask'][:, k] & np.isin(z['rows'], G) & M[z['rows'], j])[0]
        p = A[[pos[r] for r in z['rows'][sel]], j]; f = z['fov'][sel] * 1000 + z['slide'][sel]
        cr = lambda v: (lambda rv: rv - pd.Series(rv).groupby(f).transform('mean').values)(rankdata(v))
        sp = lambda a, c: np.corrcoef(rankdata(a), rankdata(c))[0, 1]; wsp = lambda a, c: np.corrcoef(cr(a), cr(c))[0, 1]
        yv, yr, yx = Y[z['rows'][sel], j], z['Y'][sel, 0, 0, k], z['Y'][sel, 1, 0, k]
        out.append(dict(dir=d, target=t, n=len(sel), sp_v10=sp(p, yv), sp_reg=sp(p, yr), sp_rev=sp(p, yx), wfov_sp_v10=wsp(p, yv), wfov_sp_reg=wsp(p, yr), wfov_sp_rev=wsp(p, yx)))
o = pd.DataFrame(out).round(3); print(o.to_string(index=False)); o.to_csv(HERE + '/n118_spearman_check.csv', index=False)
