# Origin: cc (Claude Code, 2026-12-09) - E14 composition from N110 n110_score.py / N130 BSCCM_score_cc.py (via N085 n085_score.py helpers).
# Purpose: N128 STAGE 2 pre-registered score. PRIMARY: GOAL(E14 + decomposed member) > .7087 (common-11, extra member, equal weight).
#   Kill: decomposed single mean8 <= control single mean8 (control = n110_cnxl_plain_s0_b10 / n130_n110_cnxl_plain_s0_wcls0_b01).
#   Reported: E14-wcls0 (+ member), the POOLED two-stem arm (+ member), per-marker r per direction for decomposed / pooled / control,
#   min8 / mean8 / count >= .80 (GOAL.md metric: per-marker r = mean over b10 and b01). Writes BSCCM_n128_s2_*.csv.
import glob, json, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]; src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}
exec(compile(src, P85, 'exec'), ns)
W, Y, M, names, score, c11 = ns['W'], ns['Y'], ns['M'], [str(x) for x in ns['names']], ns['score'], ns['c11']
L0 = ns['L']; SWAP = {'on': False}
def Lsw(r, d):
    if SWAP['on'] and d == 'b01':
        p = f'{W}/runs/n130_{r}_wcls0_b01/eval_preds.npz'; assert os.path.exists(p), p; return np.load(p)
    return L0(r, d)
ns['L'] = Lsw
members, comp = ns['members'], ns['comp']
pair = lambda pre, d: [np.mean([Lsw(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0]]
def e14(d):
    m, G = members(d); mem = dict(m)
    for pre in ('n103_cnxb', 'n110_cnxl', 'n110_cnxb4'):
        a, b = pair(pre, d); mem[pre + '_plain'] = a; mem[pre + '_comp'] = b
    assert len(mem) == 14; return mem, G
SINGLE = {'decomposed': {d: f'n128_s2_cnxl_decomp_s0_{d}' for d in ('b10', 'b01')},
          'pooled': {d: f'n128_s2_cnxl_pooled_s0_{d}' for d in ('b10', 'b01')},
          'control': {'b10': 'n110_cnxl_plain_s0_b10', 'b01': 'n130_n110_cnxl_plain_s0_wcls0_b01'}}
def load_single(arm, d, G):
    run = SINGLE[arm][d]; a = json.load(open(f'{W}/runs/{run}/result.json'))['args']
    c = json.load(open(f'{W}/runs/{SINGLE["control"][d]}/result.json'))['args']
    assert a['arch'] == 'convnext_large' and a['init_ssl'] == c['init_ssl'] and a['w_cls'] == c['w_cls'] and a['epochs'] == c['epochs'], run
    if arm != 'control':
        assert a.get('ext_ifc', '').endswith('sbiad452_pack_overlap5') and a['ext_test_donor'] == 'none' and float(a['ext_w']) == .5, run
        assert int(a.get('decomp_sources', 0)) == int(arm == 'decomposed'), run
        diff = {k for k in set(a) | set(c) if a.get(k) != c.get(k)} - {'out', 'ext_ifc', 'ext_w', 'ext_train_donors', 'ext_test_donor',
                                                                         'decomp_sources', 'delta_l2', 'dsu', 'dsu_stages', 'holdout_split', 'rnc', 'train_rows'}
        assert not diff, (run, 'recipe differs from the control', sorted(diff))
    z = np.load(f'{W}/runs/{run}/eval_preds.npz'); assert np.array_equal(z['G'], G), run; return z['P']
def per_marker(P, G):
    out = {}
    for j, n in enumerate(names):
        if n.startswith('single'):
            k = M[G, j] & np.isfinite(Y[G, j]); out[n.split(':')[1]] = np.corrcoef(P[k, j], Y[G[k], j])[0, 1]
    return out
rows, pm = [], []
for sw in (False, True):
    SWAP['on'] = sw; base = 'E14-wcls0' if sw else 'E14'
    for d in ('b10', 'b01'):
        mem, G = e14(d); S = {k: load_single(k, d, G) for k in SINGLE}
        sets = {base: list(mem.values()), f'{base} + decomposed': list(mem.values()) + [S['decomposed']],
                f'{base} + pooled': list(mem.values()) + [S['pooled']]}
        if not sw: sets.update({f'single {k}': [v] for k, v in S.items()})
        for k, v in sets.items():
            P = np.mean(v, 0); rows.append(dict(set=k, direction=d, GOAL=score(P, G)[0]))
            pm += [dict(set=k, direction=d, marker=t, r=r) for t, r in per_marker(P, G).items()]
df = pd.DataFrame(rows).pivot_table(index='set', columns='direction', values='GOAL', sort=False); df['GOAL'] = df[['b10', 'b01']].mean(axis=1)
pml = pd.DataFrame(pm); assert np.isfinite(pml.r).all() and np.isfinite(df.GOAL).all()
pmd = pml.groupby(['set', 'marker'], sort=False).r.mean().unstack()
df['min8'] = pmd.min(axis=1); df['argmin8'] = pmd.idxmin(axis=1); df['mean8'] = pmd.mean(axis=1); df['n_ge_.80'] = (pmd >= .8).sum(axis=1)
pmw = pml.pivot_table(index=['set', 'direction'], columns='marker', values='r', sort=False)
df.to_csv(HERE + '/BSCCM_n128_s2_scores.csv'); pmw.to_csv(HERE + '/BSCCM_n128_s2_per_marker_direction.csv'); pmd.to_csv(HERE + '/BSCCM_n128_s2_per_marker.csv')
plot = pmd.loc[[f'single {k}' for k in SINGLE]].stack().rename('value').reset_index()
plot['arm'] = plot['set'].str.replace('single ', ''); plot[['arm', 'value', 'marker']].rename(columns={'marker': 'seed'}).to_csv(HERE + '/BSCCM_n128_s2_plot.csv', index=False)
pd.set_option('display.width', 250)
print(df.round(4).to_string()); print(pmw.loc[[i for i in pmw.index if i[0].startswith('single')]].round(3).to_string()); print(pmd.round(3).to_string())
p = df.loc['E14 + decomposed', 'GOAL']; e = df.loc['E14', 'GOAL']
md, mc = df.loc['single decomposed', 'mean8'], df.loc['single control', 'mean8']
prim = 'PASS (> .7087)' if p > .7087 else 'FAIL (<= .7087)'; kill = md <= mc
print(f'PRIMARY GOAL(E14 + decomposed) = {p:.5f} vs bar .7087 (E14 {e:.5f}; E14-wcls0 + decomposed {df.loc["E14-wcls0 + decomposed", "GOAL"]:.5f}) -> {prim}; '
      f'KILL rule decomposed single mean8 {md:.4f} vs control {mc:.4f} -> {"KILLED" if kill else "not killed"}; '
      f'min8 decomposed {df.loc["single decomposed", "min8"]:.4f} / pooled {df.loc["single pooled", "min8"]:.4f} / control {df.loc["single control", "min8"]:.4f}; '
      f'VERDICT: {"IMPROVED" if p > .7087 and not kill else ("KILL" if kill else "FLAT")}')
