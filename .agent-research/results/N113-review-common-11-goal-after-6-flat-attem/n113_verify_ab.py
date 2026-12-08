"""N113: first-hand check of two assumption-breaker claims on the all-19 ensemble: HLA-DR/CD19 r inside predicted lymphocytes
(class = argmax of the model's own grp:CD3/CD19/CD56, grp:CD16, CD14 heads) and per-target slide counts on the GOAL cells."""
import glob, numpy as np
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names = ns['L'], ns['comp'], ns['members'], ns['M'], ns['Y'], ns['names']
import sys; sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
ix = {n: i for i, n in enumerate(names)}
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    P = np.mean(base + b + [comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]] + lp, 0)
    cls = np.argmax(P[:, [ix['grp:CD3/CD19/CD56'], ix['grp:CD16'], ix['single:CD14']]], 1)
    for t in ('single:HLA-DR', 'single:CD19', 'single:CD56', 'single:CD123'):
        j = ix[t]; k = M[G, j]; p, y, c = P[k, j], Y[G[k], j], cls[k]
        sl = np.unique(Lm.B.SLIDE[G[k]])
        print(d, t, 'n', k.sum(), 'slides', sl.tolist(), 'r %.3f' % np.corrcoef(p, y)[0, 1],
              ' '.join(f"{nm} n={(c == u).sum()} r={np.corrcoef(p[c == u], y[c == u])[0, 1]:.2f}" for u, nm in enumerate(('lym', 'gran', 'mono')) if (c == u).sum() > 20))
