"""N113 review diagnosis (CPU, saved predictions): per-target r per direction for E8 (record), E12, all-19; paired field bootstrap
of all-19 vs E8; ceiling-style decomposition: GOAL if b01 matched b10 per target; per-target gap to the 'both-draw' reference (N106)."""
import glob, os, sys, numpy as np, pandas as pd
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names = ns['L'], ns['comp'], ns['members'], ns['score'], ns['M'], ns['Y'], ns['c11'], ns['names']
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
EX = {'b10': 0, 'b01': 1}; NB = 2000; HERE = os.path.dirname(os.path.abspath(__file__))
def per_t(P, G): return {names[j]: np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1] for j in c11}
def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)
rows, boot = [], 0
for d in EX:
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    sets = {'E8': base, 'E12': base + b + [np.mean(lp[:2], 0), lc], 'all19': base + b + [lc] + lp}
    for k, v in sets.items():
        P = np.mean(v, 0)
        for t, r in per_t(P, G).items(): rows.append(dict(set=k, direction=d, target=t, r=r, n=int(M[G, names.index(t)].sum())))
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64); uf, inv = np.unique(fk, return_inverse=True)
    rng = np.random.default_rng(EX[d] + 100)
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    boot = boot + (wr(np.mean(sets['all19'], 0), G, Wb) - wr(np.mean(sets['E8'], 0), G, Wb)) / 2
df = pd.DataFrame(rows); df.to_csv(f'{HERE}/n113_per_target.csv', index=False)
p = df.pivot_table(index='target', columns=['set', 'direction'], values='r'); print(p.round(3).to_string())
g = df.groupby(['set', 'direction']).r.mean().unstack(); g['GOAL'] = g.mean(1); print(g.round(4))
a = p['all19']; print('GOAL if b01 per target = max(b01,b10):', round((a.b10.mean() + np.maximum(a.b01, a.b10).mean()) / 2, 4))
print('all19 - E8 paired field bootstrap: mean %.4f 95%% [%.4f, %.4f], P(<=0) %.4f' % (boot.mean(), *np.quantile(boot, [.025, .975]), (boot <= 0).mean()))
pd.DataFrame({'delta_all19_vs_E8': boot}).to_csv(f'{HERE}/n113_boot_all19_vs_E8.csv', index=False)
