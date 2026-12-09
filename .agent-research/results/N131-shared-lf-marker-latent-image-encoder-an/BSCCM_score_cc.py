"""Origin: cc (Claude Code, 2026-12-09) - E14-wcls0 composition from N130 BSCCM_score_cc.py (N085 n085_score.py helpers).
Purpose: N131 pre-registered score (GOAL metric: per-marker Pearson r on targets_v5cx_v10, mean of b10/b01; min8 / mean8 over the 8 singles).
PRIMARY (single model): mean8(shared) - mean8(control) > +.01 AND HLA-DR(shared) - HLA-DR(control) > +.02 in BOTH directions; KILL: mean8 delta <= 0.
  shared  = runs/n131_shared_s0_{b10,b01}; control = n110_cnxb4_plain_s0_b10 / n130_n110_cnxb4_plain_s0_wcls0_b01.
Secondary: per-marker deltas, min8, E14-wcls0 and E14-wcls0 + shared (extra equal-weight member): min8, mean8, legacy common-11 GOAL.
Writes n131_per_marker.csv, n131_scores.csv, n131_plot.csv (long: arm, value, seed = marker; direction-mean r)."""
import glob, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]; src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}
exec(compile(src, P85, 'exec'), ns)
W, Y, M, names, score = ns['W'], ns['Y'], ns['M'], [str(x) for x in ns['names']], ns['score']
L0 = ns['L']
def Lsw(r, d):   # E14-wcls0: every b01 member replaced by its n130 w_cls 0 twin (N130)
    if d == 'b01':
        p = f'{W}/runs/n130_{r}_wcls0_b01/eval_preds.npz'; assert os.path.exists(p), p; return np.load(p)
    return L0(r, d)
ns['L'] = Lsw
members, comp = ns['members'], ns['comp']
pair = lambda pre, d: [np.mean([Lsw(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0]]
def e14(d):
    m, G = members(d); mem = dict(m)
    for pre in ('n103_cnxb', 'n110_cnxl', 'n110_cnxb4'):
        a, b = pair(pre, d); mem[pre + '_plain'] = a; mem[pre + '_comp'] = b
    assert len(mem) == 14; return np.mean(list(mem.values()), 0), G, len(mem)
SINGLE = [n for n in names if n.startswith('single:')]
def per_marker(P, G):
    out = {}
    for n in SINGLE:
        j = names.index(n); k = M[G, j] & np.isfinite(Y[G, j]); out[n] = np.corrcoef(P[k, j], Y[G[k], j])[0, 1]
    return out
RUN = {'control': {'b10': 'n110_cnxb4_plain_s0_b10', 'b01': 'n130_n110_cnxb4_plain_s0_wcls0_b01'},
       'shared': {'b10': 'n131_shared_s0_b10', 'b01': 'n131_shared_s0_b01'}}
pm, gl = [], []
for d in ('b10', 'b01'):
    E, G, nm = e14(d); sets = {'E14-wcls0': E}
    for arm, rr in RUN.items():
        z = np.load(f'{W}/runs/{rr[d]}/eval_preds.npz'); assert np.array_equal(z['G'], G), (arm, d); sets[arm] = z['P']
    sets['E14-wcls0 + shared'] = (E * nm + sets['shared']) / (nm + 1)
    for k, P in sets.items():
        pm += [dict(set=k, direction=d, target=t, r=v) for t, v in per_marker(P, G).items()]; gl.append(dict(set=k, direction=d, GOAL=score(P, G)[0]))
pm = pd.DataFrame(pm); gl = pd.DataFrame(gl).pivot(index='set', columns='direction', values='GOAL'); gl['GOAL'] = gl[['b10', 'b01']].mean(1)
wide = pm.pivot_table(index=['set', 'target'], columns='direction', values='r', sort=False); wide['mean'] = wide[['b10', 'b01']].mean(1)
tab = wide['mean'].unstack('target')[SINGLE]
sc = pd.DataFrame({'min8': tab.min(1), 'mean8': tab.mean(1), 'n_ge_.80': (tab >= .8).sum(1), 'argmin': tab.idxmin(1)}).join(gl)
wide.to_csv(HERE + '/n131_per_marker.csv'); sc.to_csv(HERE + '/n131_scores.csv')
pd.DataFrame([dict(arm=a, value=tab.loc[a, t], seed=t.split(':')[1]) for a in ('control', 'shared') for t in SINGLE]).to_csv(HERE + '/n131_plot.csv', index=False)
print(wide.round(4).to_string()); print(sc.round(4).to_string())
dm = sc.loc['shared', 'mean8'] - sc.loc['control', 'mean8']
hd = {d: wide.loc[('shared', 'single:HLA-DR'), d] - wide.loc[('control', 'single:HLA-DR'), d] for d in ('b10', 'b01')}
ok = dm > .01 and all(v > .02 for v in hd.values())
v = 'PASS (IMPROVED)' if ok else ('KILL (mean8 delta <= 0)' if dm <= 0 else 'FLAT (mean8 delta > 0, gate not met)')
print(f"PRIMARY mean8 delta {dm:+.4f} (bar > +.01); HLA-DR delta b10 {hd['b10']:+.4f} b01 {hd['b01']:+.4f} (bar > +.02 both) -> {v}; "
      f"min8 shared {sc.loc['shared', 'min8']:.4f} vs control {sc.loc['control', 'min8']:.4f}; E14-wcls0 + shared min8 {sc.loc['E14-wcls0 + shared', 'min8']:.4f} "
      f"(E14-wcls0 {sc.loc['E14-wcls0', 'min8']:.4f}), GOAL {sc.loc['E14-wcls0 + shared', 'GOAL']:.5f} (E14-wcls0 {sc.loc['E14-wcls0', 'GOAL']:.5f})")
