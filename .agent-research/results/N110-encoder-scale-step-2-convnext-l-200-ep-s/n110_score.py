"""N110 PRE-REGISTERED score (PREREG_N110.md, 2026-12-07 09:08:49; scorer first written 2026-12-08 before any N110 fine-tune finished,
revised after gate 421323d0 before any B400 run existed).
Modes
  --interim            L arm only. Secondary sets only (never E14), NO verdict. Writes n110_scores_interim.csv.
  (default)            PRIMARY = E14 = E10 + cnxl_plain + cnxl_comp + cnxb4_plain + cnxb4_comp; requires all 8 B400 runs.
  --b400-failed WHY    PRIMARY = E12 = E10 + the two L members (pre-registered fallback when B400 failed to launch or finish).
  Partial B400 output without --b400-failed is an error.
Bar .7021 (record .6967 + 2 x .0027); kill: PRIMARY <= GOAL(E10) computed exactly here (pre-registration: '<= .6993 (= E10)').
Every member run is checked for provenance (result.json arch + init_ssl encoder + held-out rows); B400 predictions must differ from N103's.
Secondary: E12, E12' (E10 + B400), swap sets (E10 with the two ConvNeXt-S members replaced: by L -> 'swap10-L'; by L + B400 ->
'best-12 swap'), MM3, per-target deltas vs E10, plain single models per seed and seed means, paired field-bootstrap CIs vs E8 and E10
(2000 resamples per direction, independent streams). CSVs are written only after all finite-value guards."""
import argparse, glob, json, os, sys, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--interim', action='store_true'); ap.add_argument('--b400-failed', default='')
A = ap.parse_args(); assert not (A.interim and A.b400_failed)
P85 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N085-stronger-members-convnext-s-with-120-ep/n085_score.py'
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = ns['L'], ns['comp'], ns['members'], ns['score'], ns['M'], ns['Y'], ns['c11'], ns['names'], ns['W']
sys.path.insert(0, glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); NB = 2000; R = W_ + '/runs/'
PARTS = ('plain_s0', 'plain_s1', 'tpfov_s0', 'panel_s0'); EX = {'b10': 0, 'b01': 1}   # b10 tests draw 0 -> SSL excluded draw 0
ARMS = {'n103_cnxb': ('convnext_base', 'n103_ssl_cnxb_200_ex'), 'n110_cnxl': ('convnext_large', 'n110_ssl_cnxl_200_ex'),
        'n110_cnxb4': ('convnext_base', 'n110_ssl_cnxb_400_ex')}
nb4 = sum(os.path.exists(f'{R}n110_cnxb4_{p}_{d}/eval_preds.npz') for p in PARTS for d in EX)
if A.interim: B4 = False
elif A.b400_failed:
    assert nb4 < 8, 'B400 arm is complete: the pre-registered PRIMARY is E14, the fallback is not allowed (gate 7713b3e7 XF2)'
    B4 = False; print('B400 declared failed:', A.b400_failed, f'({nb4}/8 runs present)')
else:
    assert nb4 == 8, f'B400 arm incomplete ({nb4}/8 runs): wait, or declare --b400-failed WHY'; B4 = True


SRC = {'n103_cnxb': None, 'n110_cnxl': 'n103_cnxb', 'n110_cnxb4': 'n103_cnxb'}   # recipe twin whose args must match except arch/encoder/out


def check(pre, part, d):
    run = f'{pre}_{part}_{d}'; a = json.load(open(R + run + '/result.json'))['args']; arch, enc = ARMS[pre]
    assert a['arch'] == arch and a['init_ssl'] == f'{R}{enc}{EX[d]}/encoder_final.pt', (run, a['arch'], a['init_ssl'])
    assert not a.get('init_full'), (run, 'init_full would overwrite the SSL encoder')   # gate 7713b3e7 XF1
    if SRC[pre]:
        t = json.load(open(f'{R}{SRC[pre]}_{part}_{d}/result.json'))['args']
        diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'arch', 'init_ssl'}
        extra = {k for k in diff if k not in t}   # options added to train_lf after the twin ran (N114-N119) must sit at their off-default
        assert all(a.get(k) in (None, '', 0, 0.0, -1, '3') for k in extra), (run, 'new option not at default', sorted(extra))
        assert not (diff - extra), (run, 'recipe differs from its N103 twin', sorted(diff - extra))
    return run


def not_a_copy(x, y, what):   # an affine copy of N103's predictions (r = 1 on every target) carries no new-encoder signal
    r = [abs(np.corrcoef(x[:, j], y[:, j])[0, 1]) for j in c11]
    assert max(r) < .9999, (what, 'predictions are an affine copy of N103', round(max(r), 6))


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; y = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = y - (ww * y).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


def pair(pre, d, G):
    pl = [L(check(pre, f'plain_s{s}', d)[:-4], d) for s in (0, 1)]
    for z in pl: assert np.array_equal(z['G'], G)
    check(pre, 'tpfov_s0', d); check(pre, 'panel_s0', d)
    cp, cg = comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d); assert np.array_equal(cg, G)
    return [np.mean([z['P'] for z in pl], 0), cp]


rows, bE8, bE10, pt = [], {}, {}, []
for d in EX:
    m, G = members(d); base = list(m.values()); no_s = [v for k, v in m.items() if k not in ('cnxs_plain', 'cnxs_comp')]
    b, l = pair('n103_cnxb', d, G), pair('n110_cnxl', d, G)
    for x, y, w in zip(l, b, ('plain', 'comp')): not_a_copy(x, y, f'L {w} {d}')
    sets = {'E8': base, 'E10': base + b, 'E12 = E10 + L': base + b + l, 'swap10-L (E10, ConvNeXt-S -> L)': no_s + b + l}
    if B4:
        b4 = pair('n110_cnxb4', d, G)
        for x, y, w in zip(b4, b, ('plain', 'comp')): not_a_copy(x, y, f'B400 {w} {d}')
        sets.update({"E12' = E10 + B400": base + b + b4, 'best-12 swap (E10, ConvNeXt-S -> L + B400)': no_s + b + l + b4,
                     'E14 = E10 + L + B400': base + b + l + b4})
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64); uf, inv = np.unique(fk, return_inverse=True)
    rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e8b, e10b = wr(np.mean(sets['E8'], 0), G, Wb), wr(np.mean(sets['E10'], 0), G, Wb)
    E10 = np.mean(sets['E10'], 0)
    for k, v in sets.items():
        P = np.mean(v, 0); g, mm = score(P, G); rows.append(dict(set=k, direction=d, GOAL=g, MM3=mm))
        if k != 'E8':
            q = wr(P, G, Wb); bE8[k] = bE8.get(k, 0) + (q - e8b) / 2; bE10[k] = bE10.get(k, 0) + (q - e10b) / 2
        if k not in ('E8', 'E10'):
            for j in c11:
                kk = M[G, j]
                pt.append(dict(set=k, direction=d, target=names[j],
                               delta_vs_E10=np.corrcoef(P[kk, j], Y[G[kk], j])[0, 1] - np.corrcoef(E10[kk, j], Y[G[kk], j])[0, 1]))
    singles = {'L plain': [check('n110_cnxl', f'plain_s{s}', d) for s in (0, 1)],
               'B plain': [check('n103_cnxb', f'plain_s{s}', d) for s in (0, 1)],
               'S plain': ['n085_cnxs120_plain_s0_b10', 'n085_cnxs120_plain_s1_b10'] if d == 'b10' else ['n083_cnxs120_s0_b01', 'n084_cnxs120_s1_b01']}
    if B4: singles['B400 plain'] = [check('n110_cnxb4', f'plain_s{s}', d) for s in (0, 1)]
    for k, runs in singles.items():
        v = [score(L(r[:-4], d)['P'], G)[0] for r in runs]
        for s, x in enumerate(v): rows.append(dict(set=f'single {k} s{s}', direction=d, GOAL=x, MM3=np.nan))
        rows.append(dict(set=f'single {k} seed mean', direction=d, GOAL=float(np.mean(v)), MM3=np.nan))
df = pd.DataFrame(rows); assert np.isfinite(df.GOAL).all(), 'undefined GOAL in some direction'
for bb in (bE8, bE10):
    for k in bb: assert np.isfinite(bb[k]).all(), ('undefined bootstrap', k)
s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False, dropna=False)
s['GOAL'] = s[['b10', 'b01']].mean(axis=1, skipna=False)
s['MM3'] = df.groupby('set', sort=False).MM3.mean()
for ref, bb in (('E8', bE8), ('E10', bE10)):
    s[f'delta_vs_{ref}'] = s.GOAL - s.loc[ref, 'GOAL']
    s[f'ci_lo_vs_{ref}'] = [np.quantile(bb[k], .025) if k in bb else np.nan for k in s.index]
    s[f'ci_hi_vs_{ref}'] = [np.quantile(bb[k], .975) if k in bb else np.nan for k in s.index]
tag = '_interim' if A.interim else ''
s.to_csv(f'{HERE}/n110_scores{tag}.csv'); pd.DataFrame(pt).to_csv(f'{HERE}/n110_per_target{tag}.csv', index=False)
print(s.round(5).to_string())
if A.interim:
    print('INTERIM: secondary sets only; no verdict (the pre-registered PRIMARY needs the B400 arm or --b400-failed).')
else:
    prim = 'E14 = E10 + L + B400' if B4 else 'E12 = E10 + L'; p = s.loc[prim, 'GOAL']; e10 = s.loc['E10', 'GOAL']
    print(f'PRIMARY GOAL({prim}) = {p:.5f} (E10 {e10:.5f}) ->',
          'IMPROVED (> .7021)' if p > .7021 else ('KILLED (<= E10)' if p <= e10 + 1e-6 else 'FLAT (E10 < x <= .7021)'))   # 1e-6: float32 averaging of exact E10 copies (gate XF3)
