"""N119 PRE-REGISTERED scorer (item Plan 2026-12-08 18:48:41 CET; written before any N119 job).
PRIMARY: GOAL(E12 + RNC w=0.2 member as 13th) > .7021 AND > GOAL(E12 + L plain s4 as 13th) (ordinary-member control).
Kill: both arms' single GOAL <= .6785 (8 L plain seeds mean) AND within-lymph r of HLA-DR and CD19 not above the paired control
n110_cnxl_plain_s0 in both directions. Secondary: single vs paired control and vs mean + 2 sd of 8 seeds; within-lineage r (N116 test
gate = argmax of E12's grp:CD3/CD19/CD56, grp:CD16, single:CD14 heads) per target; residual r with L plain s0; w=1.0 arm (descriptive).
Provenance: runs complete; args == n110_cnxl_plain_s0_<d> except out, rnc ('w=0.2' / 'w=1.0'); other new options at default."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = (ns[k] for k in ('L', 'comp', 'members', 'score', 'M', 'Y', 'c11', 'names', 'W'))
sys.path.insert(0, glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; EX = {'b10': 0, 'b01': 1}; NB = 2000; ARMS = {'rnc02': 'w=0.2', 'rnc10': 'w=1.0'}
fkey = lambda G: Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64)
lpn = lambda s: f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}"
gidx = [list(names).index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; LIN = ('lymph', 'gran', 'mono')


def check(d, arm):
    run = f'n119_cnxl_plain_{arm}_s0_{d}'; assert os.path.exists(R + run + '/result.json'), (run, 'incomplete')
    a = json.load(open(R + run + '/result.json'))['args']; t = json.load(open(R + f'n110_cnxl_plain_s0_{d}/result.json'))['args']
    assert str(a['rnc']) == ARMS[arm], (run, a['rnc'])
    diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'rnc'}
    assert all(a.get(k) in (None, '', 0, 0.0, -1, '3') for k in diff if k not in t), (run, sorted(diff))
    assert not (diff & set(t)), (run, sorted(diff & set(t)))


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


r_ = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 20 else np.nan
rows, boot, per_t, rres, within = [], {}, [], [], []
for d in EX:
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = {s: L(lpn(s), d)['P'] for s in range(8)}; lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    A = {}
    for arm in ARMS:
        check(d, arm); x = L(f'n119_cnxl_plain_{arm}_s0', d); assert np.array_equal(x['G'], G); A[arm] = x['P']
    E12m = base + b + [np.mean([lp[0], lp[1]], 0), lc]; E12 = np.mean(E12m, 0)
    sets = {'E12': E12, 'E12 + RNC w0.2 (PRIMARY)': np.mean(E12m + [A['rnc02']], 0), 'E12 + RNC w1.0': np.mean(E12m + [A['rnc10']], 0),
            'E12 + L plain s4 (control)': np.mean(E12m + [lp[4]], 0), 'single RNC w0.2': A['rnc02'], 'single RNC w1.0': A['rnc10'],
            'single L plain s0 (paired control)': lp[0], **{f'single L plain s{s}': lp[s] for s in range(1, 8)}}
    fk = fkey(G); uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e12b = wr(E12, G, Wb); ctlb = wr(sets['E12 + L plain s4 (control)'], G, Wb)
    for k_, P in sets.items():
        rows.append(dict(set=k_, direction=d, GOAL=score(P, G)[0])); wb = wr(P, G, Wb)
        boot[k_] = boot.get(k_, 0) + (wb - e12b) / 2
        if k_ == 'E12 + RNC w0.2 (PRIMARY)': boot['RNC w0.2 - s4 control'] = boot.get('RNC w0.2 - s4 control', 0) + (wb - ctlb) / 2
        for j in c11: per_t.append(dict(set=k_, direction=d, target=names[j], r=np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1]))
    cls = np.argmax(E12[:, gidx], 1)
    for c, lin in enumerate(LIN):
        for j in c11:
            k = M[G, j] & (cls == c); y = Y[G[k], j]
            within.append(dict(direction=d, lineage=lin, target=names[j], n=int(k.sum()), r_control_s0=r_(lp[0][k, j], y),
                               r_rnc02=r_(A['rnc02'][k, j], y), r_rnc10=r_(A['rnc10'][k, j], y), r_E12=r_(E12[k, j], y)))
    for j in c11:
        k = M[G, j]; y = Y[G[k], j]
        rres.append(dict(direction=d, target=names[j], **{f'resid_r_{x}_vs_lplain_s0': np.corrcoef(P_[k, j] - y, lp[0][k, j] - y)[0, 1]
                                                          for x, P_ in (('rnc02', A['rnc02']), ('rnc10', A['rnc10']), ('s4', lp[4]))}))
df = pd.DataFrame(rows); s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False); s['GOAL'] = s[['b10', 'b01']].mean(1)
assert np.isfinite(s.GOAL).all(); s['delta_vs_E12'] = s.GOAL - s.loc['E12', 'GOAL']
s['ci_lo_vs_E12'] = [np.quantile(boot[k], .025) for k in s.index]; s['ci_hi_vs_E12'] = [np.quantile(boot[k], .975) for k in s.index]
assert np.isfinite(s.values).all(), 'non-finite score or CI'   # gate AF3
wi = pd.DataFrame(within); rr = pd.DataFrame(rres)
s.round(5).to_csv(f'{HERE}/n119_scores.csv'); pd.DataFrame(per_t).to_csv(f'{HERE}/n119_per_target.csv', index=False)
wi.to_csv(f'{HERE}/n119_within_lineage.csv', index=False); rr.to_csv(f'{HERE}/n119_resid_corr.csv', index=False)
print(s.round(5).to_string()); print(wi[wi.lineage == 'lymph'].round(3).to_string(index=False)); print(rr.round(3).to_string(index=False))
seeds = np.array([s.loc['single L plain s0 (paired control)', 'GOAL']] + [s.loc[f'single L plain s{i}', 'GOAL'] for i in range(1, 8)])
p, ctl = s.loc['E12 + RNC w0.2 (PRIMARY)', 'GOAL'], s.loc['E12 + L plain s4 (control)', 'GOAL']; lo, hi = np.quantile(boot['RNC w0.2 - s4 control'], [.025, .975])
assert np.isfinite([lo, hi]).all(), ('non-finite RNC-vs-s4 CI', lo, hi)   # gate 7e2f21a0 AF1/CF5
lw = wi[(wi.lineage == 'lymph') & wi.target.isin(['single:HLA-DR', 'single:CD19'])]
assert len(lw) == 4 and np.isfinite(lw[['r_rnc02', 'r_rnc10', 'r_control_s0']].values).all(), lw   # gate AF3
mech = bool((lw.r_rnc02 > lw.r_control_s0).all() or (lw.r_rnc10 > lw.r_control_s0).all())   # gate bc525c50 AF2: one arm must beat the control on all 4
kill = s.loc['single RNC w0.2', 'GOAL'] <= .6785 and s.loc['single RNC w1.0', 'GOAL'] <= .6785 and not mech
v = 'IMPROVED' if (p > .7021 and p > ctl) else ('KILL' if kill else 'FLAT')
print(f'PRIMARY GOAL(E12+RNC w0.2) = {p:.5f} vs bar .7021 and control E12+s4 {ctl:.5f} (diff {p - ctl:+.5f}, 95% CI [{lo:+.5f}, {hi:+.5f}]); '
      f'single w0.2 {s.loc["single RNC w0.2", "GOAL"]:.5f}, w1.0 {s.loc["single RNC w1.0", "GOAL"]:.5f} (8-seed mean {seeds.mean():.5f}, sd {seeds.std(ddof=1):.5f}, '
      f'paired s0 {seeds[0]:.5f}); within-lymph HLA-DR & CD19 above control in both directions (one arm on all 4): {mech} -> {v}')
