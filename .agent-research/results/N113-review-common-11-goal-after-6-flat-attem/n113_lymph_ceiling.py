"""N113 ceiling (oracle, uses test labels; NOT a result): if within predicted-lymphocyte cells the all-19 prediction for
CD3/CD19/CD56/HLA-DR (+ grp:CD3/CD19/CD56) had within-lymph r = R (same within-lymph mean and sd as now), what is the GOAL?
Oracle construction: p_l' = mean_l + sd_l * (R * z(y_l) + sqrt(1-R^2) * z(e)), e = residual of p_l on y_l (keeps p's own noise)."""
import glob, sys, numpy as np, pandas as pd
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names, c11 = ns['L'], ns['comp'], ns['members'], ns['M'], ns['Y'], ns['names'], ns['c11']
ix = {n: i for i, n in enumerate(names)}; T = ['single:CD3', 'single:CD19', 'single:CD56', 'single:HLA-DR', 'grp:CD3/CD19/CD56']
z = lambda v: (v - v.mean()) / v.std()
rows = []
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    P = np.mean(base + b + [comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]] + lp, 0)
    cls = np.argmax(P[:, [ix['grp:CD3/CD19/CD56'], ix['grp:CD16'], ix['single:CD14']]], 1)
    for R in (None, .3, .5, .7):
        tot = []
        for j in c11:
            k = M[G, j]; p = P[k, j].copy(); y = Y[G[k], j]
            if names[j] in T and R is not None:
                q = cls[k] == 0; pl, yl = p[q], y[q]; r0 = np.corrcoef(pl, yl)[0, 1]
                if R > r0:
                    e = z(pl) - r0 * z(yl); p[q] = pl.mean() + pl.std() * z(R * z(yl) + np.sqrt(1 - R ** 2) * z(e))
            tot.append(np.corrcoef(p, y)[0, 1])
            rows.append(dict(direction=d, R=R if R is not None else 'now', target=names[j], r=tot[-1]))
df = pd.DataFrame(rows); df.to_csv('n113_lymph_ceiling.csv', index=False)
g = df.groupby(['R', 'direction']).r.mean().unstack(); g['GOAL'] = g.mean(1); print(g.round(4))
print(df[df.target.isin(T)].pivot_table(index='target', columns=['R', 'direction'], values='r').round(3).to_string())
