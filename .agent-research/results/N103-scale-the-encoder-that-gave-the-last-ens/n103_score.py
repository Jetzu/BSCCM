"""N103 PRE-REGISTERED score (item Plan 2026-12-04; script written 2026-12-07 before any fine-tune finished).
PRIMARY: GOAL(E8 + cnxb_plain + cnxb_comp, 10 equal members) > .7021; kill <= .6967.
cnxb_plain = mean(n103_cnxb_plain_s0, _s1); cnxb_comp = n103_cnxb_tpfov_s0 singles + n103_cnxb_panel_s0 pooled (N085 comp()).
Secondary: E8 with cnxs_plain/cnxs_comp replaced by cnxb_plain/cnxb_comp (E8-swap); cnxb plain single vs cnxs plain single (seed means);
MM3; paired field-bootstrap CI vs E8 (ens_boot.py logic: 2000 resamples per direction, independent streams). Writes n103_scores.csv."""
import glob, os, sys, numpy as np, pandas as pd
P85 = '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py'
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11 = ns['L'], ns['comp'], ns['members'], ns['score'], ns['M'], ns['Y'], ns['c11']
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); NB = 2000


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; y = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = y - (ww * y).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


rows, boot = [], {}
for d in ('b10', 'b01'):
    m, G = members(d)
    pl = [L(f'n103_cnxb_plain_s{s}', d) for s in (0, 1)]
    for z in pl: assert np.array_equal(z['G'], G)
    cp, cg = comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d); assert np.array_equal(cg, G)
    new = {'cnxb_plain': np.mean([z['P'] for z in pl], 0), 'cnxb_comp': cp}
    sets = {'E8': list(m.values()), 'E10 = E8 + cnxb_plain + cnxb_comp (PRIMARY)': list(m.values()) + list(new.values()),
            'E8-swap (cnxs -> cnxb)': [v for k, v in m.items() if k not in ('cnxs_plain', 'cnxs_comp')] + list(new.values())}
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64); uf, inv = np.unique(fk, return_inverse=True)
    rng = np.random.default_rng({'b10': 0, 'b01': 1}[d])
    W = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    bE8 = wr(np.mean(sets['E8'], 0), G, W)
    for k, v in sets.items():
        P = np.mean(v, 0); g, mm = score(P, G); rows.append(dict(set=k, direction=d, GOAL=g, MM3=mm))
        if k != 'E8': boot[k] = boot.get(k, 0) + (wr(P, G, W) - bE8) / 2
    for k, P in (('cnxb plain single (seed mean)', None), ('cnxs plain single (seed mean)', None)):
        runs = [f'n103_cnxb_plain_s{s}' for s in (0, 1)] if 'cnxb' in k else (
            ['n085_cnxs120_plain_s0', 'n085_cnxs120_plain_s1'] if d == 'b10' else ['n083_cnxs120_s0', 'n084_cnxs120_s1'])
        rows.append(dict(set=k, direction=d, GOAL=float(np.mean([score(L(r, d)['P'], G)[0] for r in runs])), MM3=np.nan))
df = pd.DataFrame(rows); assert np.isfinite(df.GOAL).all(), 'undefined GOAL in some direction'   # gate 8ad4aca3 XF3: never average over a missing direction
s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False, dropna=False)
s['GOAL'] = s[['b10', 'b01']].mean(axis=1, skipna=False); s['MM3'] = df.groupby('set', sort=False).MM3.mean()
e8 = s.loc['E8', 'GOAL']; s['delta_vs_E8'] = s.GOAL - e8
s['ci_lo'] = [np.quantile(boot[k], .025) if k in boot else np.nan for k in s.index]
s['ci_hi'] = [np.quantile(boot[k], .975) if k in boot else np.nan for k in s.index]
p = s.loc['E10 = E8 + cnxb_plain + cnxb_comp (PRIMARY)', 'GOAL']; assert np.isfinite(p) and all(np.isfinite(boot[k]).all() for k in boot)
s.to_csv(HERE + '/n103_scores.csv'); print(s.round(5).to_string())   # written only after the guards (gate 8f1d195b XF1)
print(f'PRIMARY GOAL(E10) = {p:.4f} ->', 'IMPROVED (> .7021)' if p > .7021 else ('KILLED (<= .6967)' if p <= .6967 else 'FLAT (.6967 < E10 <= .7021)'))
