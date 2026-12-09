"""N115 PRE-REGISTERED scorer (item Plan 2026-12-08 12:20:04 CET + AMENDMENT 17:57:51 CET; written before any N115 run finished).
PRIMARY: GOAL(E12 + DSU member as 13th member) > .7021 AND > GOAL(E12 + fresh L plain s4 as 13th member) (ordinary-member control).
Kill: single DSU GOAL <= .6785 (mean of the 8 L plain seeds, N112). Secondary: single vs paired control n110_cnxl_plain_s0 and vs the
8-seed distribution (> mean + 2 sd = .6851 = single-model gain); per target; residual r with the L plain s0 member; E12 with the L plain
member (mean of s0, s1) replaced by mean(s1, DSU) [s0 -> its DSU twin] and by DSU alone; paired field-bootstrap CIs vs E12 and DSU vs s4.
Provenance: runs complete; args == n110_cnxl_plain_s0_<d> except out, dsu (.5), dsu_stages ('2,3'); other new options at default."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = (ns[k] for k in ('L', 'comp', 'members', 'score', 'M', 'Y', 'c11', 'names', 'W'))
sys.path.insert(0, glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; EX = {'b10': 0, 'b01': 1}; NB = 2000
fkey = lambda G: Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64)
lpn = lambda s: f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}"


def check(d):
    run = f'n115_cnxl_plain_dsu_s0_{d}'; assert os.path.exists(R + run + '/result.json'), (run, 'incomplete')
    a = json.load(open(R + run + '/result.json'))['args']; t = json.load(open(R + f'n110_cnxl_plain_s0_{d}/result.json'))['args']
    assert float(a['dsu']) == .5 and str(a['dsu_stages']) == '2,3', run
    diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'dsu', 'dsu_stages'}
    assert all(a.get(k) in (None, '', 0, 0.0, -1) for k in diff if k not in t), (run, sorted(diff))
    assert not (diff & set(t)), (run, sorted(diff & set(t)))


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


rows, boot, per_t, rres = [], {}, [], []
for d in EX:
    check(d); m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = {s: L(lpn(s), d)['P'] for s in range(8)}; lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    ds = L('n115_cnxl_plain_dsu_s0', d); assert np.array_equal(ds['G'], G); D = ds['P']
    E12m = base + b + [np.mean([lp[0], lp[1]], 0), lc]; E12 = np.mean(E12m, 0)
    sets = {'E12': E12, 'E12 + DSU (PRIMARY)': np.mean(E12m + [D], 0), 'E12 + L plain s4 (control)': np.mean(E12m + [lp[4]], 0),
            'E12, L member = mean(s1, DSU)': np.mean(base + b + [np.mean([lp[1], D], 0), lc], 0),
            'E12, L member = DSU': np.mean(base + b + [D, lc], 0), 'single DSU s0': D, 'single L plain s0 (paired control)': lp[0],
            **{f'single L plain s{s}': lp[s] for s in range(1, 8)}}
    fk = fkey(G); uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e12b = wr(E12, G, Wb); ctlb = wr(sets['E12 + L plain s4 (control)'], G, Wb)
    for k_, P in sets.items():
        rows.append(dict(set=k_, direction=d, GOAL=score(P, G)[0])); wb = wr(P, G, Wb)
        boot[k_] = boot.get(k_, 0) + (wb - e12b) / 2
        if k_ == 'E12 + DSU (PRIMARY)': boot['DSU - s4 control'] = boot.get('DSU - s4 control', 0) + (wb - ctlb) / 2
        for j in c11: per_t.append(dict(set=k_, direction=d, target=names[j], r=np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1]))
    for j in c11:
        k = M[G, j]; y = Y[G[k], j]
        rres.append(dict(direction=d, target=names[j], resid_r_dsu_vs_lplain_s0=np.corrcoef(D[k, j] - y, lp[0][k, j] - y)[0, 1],
                         resid_r_s4_vs_lplain_s0=np.corrcoef(lp[4][k, j] - y, lp[0][k, j] - y)[0, 1]))
df = pd.DataFrame(rows); s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False); s['GOAL'] = s[['b10', 'b01']].mean(1)
assert np.isfinite(s.GOAL).all(); s['delta_vs_E12'] = s.GOAL - s.loc['E12', 'GOAL']
s['ci_lo_vs_E12'] = [np.quantile(boot[k], .025) for k in s.index]; s['ci_hi_vs_E12'] = [np.quantile(boot[k], .975) for k in s.index]
assert np.isfinite(s.values).all(), 'non-finite score or CI'   # gate AF3
s.round(5).to_csv(f'{HERE}/n115_scores.csv'); pd.DataFrame(per_t).to_csv(f'{HERE}/n115_per_target.csv', index=False)
rr = pd.DataFrame(rres); rr.to_csv(f'{HERE}/n115_resid_corr.csv', index=False)
print(s.round(5).to_string()); print(rr.round(3).to_string(index=False))
seeds = np.array([s.loc['single L plain s0 (paired control)', 'GOAL']] + [s.loc[f'single L plain s{i}', 'GOAL'] for i in range(1, 8)])
p, ctl, sd_ = s.loc['E12 + DSU (PRIMARY)', 'GOAL'], s.loc['E12 + L plain s4 (control)', 'GOAL'], s.loc['single DSU s0', 'GOAL']
lo, hi = np.quantile(boot['DSU - s4 control'], [.025, .975]); assert np.isfinite([lo, hi]).all()   # gate AF3
v = 'IMPROVED' if (p > .7021 and p > ctl) else ('KILL' if sd_ <= .6785 else 'FLAT')
print(f'PRIMARY GOAL(E12+DSU) = {p:.5f} vs bar .7021 and control E12+s4 {ctl:.5f} (DSU - control {p - ctl:+.5f}, 95% CI [{lo:+.5f}, {hi:+.5f}]); '
      f'single DSU {sd_:.5f} (8-seed mean {seeds.mean():.5f}, sd {seeds.std(ddof=1):.5f}, paired s0 {seeds[0]:.5f}) -> {v}')
