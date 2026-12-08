"""N112 PRE-REGISTERED score (item Plan, 2026-12-08, before any N112 job; scorer written before any N112 run finished).
PRIMARY: GOAL(E10 + cnxl_comp + cnxl_plain_s4.._s7 (fresh seeds only) as 4 separate members; 15 members) > .7021.
Kill: PRIMARY <= GOAL(E12) computed exactly here (+1e-6 float tolerance). Secondary: the 4 L plain seeds as ONE member; + N110 B400
members when all 8 B400 runs have result.json; single L plain per seed and 4-seed mean; paired field-bootstrap CIs vs E10 and E12.
Provenance (per run): result.json present (train_lf writes it last), arch/init_ssl as expected, no --init-full, args equal to the
L plain s0 twin except out/seed; new seeds not an affine copy of s0/s1 (mean |r| over targets on labelled cells < .9999)."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py'
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = ns['L'], ns['comp'], ns['members'], ns['score'], ns['M'], ns['Y'], ns['c11'], ns['names'], ns['W']
sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; NB = 2000; EX = {'b10': 0, 'b01': 1}
PARTS = ('plain_s0', 'plain_s1', 'tpfov_s0', 'panel_s0')
B4 = all(os.path.exists(f'{R}n110_cnxb4_{p}_{d}/result.json') for p in PARTS for d in EX)


def args(run):
    assert os.path.exists(R + run + '/result.json'), (run, 'incomplete: no result.json')
    return json.load(open(R + run + '/result.json'))['args']


def check_L(run, d):
    a = args(run); enc = f'{R}n110_ssl_cnxl_200_ex{EX[d]}/encoder_final.pt'
    assert a['arch'] == 'convnext_large' and a['init_ssl'] == enc and not a.get('init_full'), run
    t = args(f'n110_cnxl_plain_s0_{d}'); diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'seed'}
    assert not diff, (run, sorted(diff))


def labelled_mean_r(x, y, G):
    return float(np.mean([abs(np.corrcoef(x[M[G, j], j], y[M[G, j], j])[0, 1]) for j in c11]))


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


rows, bE10, bE12, curve = [], {}, {}, []
for d in EX:
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = []   # index = seed 0..7: s0/s1 N110, s2/s3 N111, s4-s7 N112 (fresh)
    for s in range(8):
        pre = 'n110' if s < 2 else ('n111' if s < 4 else 'n112'); run = f'{pre}_cnxl_plain_s{s}_{d}'; check_L(run, d)
        z = L(run[:-4], d); assert np.array_equal(z['G'], G); lp.append(z['P'])
    for s in range(4, 8):
        for o in range(s): assert labelled_mean_r(lp[s], lp[o], G) < .9999, (d, s, o, 'affine copy')
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    sets = {'E10': base + b, 'E12 (N110: L plain s0/s1 mean + L comp)': base + b + [np.mean(lp[:2], 0), lc],
            'PRIMARY: E10 + L comp + fresh L plain s4..s7 separate': base + b + [lc] + lp[4:],
            'N111 set (s0..s3 separate)': base + b + [lc] + lp[:4],
            'all 8 L plain seeds separate (19 members)': base + b + [lc] + lp,
            'E10 + L comp + fresh 4-seed mean (one member)': base + b + [lc, np.mean(lp[4:], 0)]}
    if B4:
        b4 = [np.mean([L(f'n110_cnxb4_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n110_cnxb4_tpfov_s0', 'n110_cnxb4_panel_s0', d)[0]]
        sets['PRIMARY set + B400 members'] = base + b + [lc] + lp[4:] + b4
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64); uf, inv = np.unique(fk, return_inverse=True)
    rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e10b, e12b = wr(np.mean(sets['E10'], 0), G, Wb), wr(np.mean(sets['E12 (N110: L plain s0/s1 mean + L comp)'], 0), G, Wb)
    for k, v in sets.items():
        P = np.mean(v, 0); rows.append(dict(set=k, direction=d, GOAL=score(P, G)[0], MM3=score(P, G)[1]))
        q = wr(P, G, Wb); bE10[k] = bE10.get(k, 0) + (q - e10b) / 2; bE12[k] = bE12.get(k, 0) + (q - e12b) / 2
    v = [score(x, G)[0] for x in lp]
    for s, x in enumerate(v): rows.append(dict(set=f'single L plain s{s}', direction=d, GOAL=x, MM3=np.nan))
    rows.append(dict(set='single L plain 8-seed mean of scores', direction=d, GOAL=float(np.mean(v)), MM3=np.nan))
    rest = np.mean(base + b + [lc], 0); F4 = np.mean(lp[4:], 0)
    for w in np.round(np.arange(0, .61, .05), 2): curve.append(dict(direction=d, w=w, GOAL=score((1 - w) * rest + w * F4, G)[0]))
df = pd.DataFrame(rows); assert np.isfinite(df.GOAL).all()
for bb in (bE10, bE12):
    for k in bb: assert np.isfinite(bb[k]).all(), k
s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False, dropna=False)
s['GOAL'] = s[['b10', 'b01']].mean(axis=1, skipna=False); s['MM3'] = df.groupby('set', sort=False).MM3.mean()
for ref, bb, key in (('E10', bE10, 'E10'), ('E12', bE12, 'E12 (N110: L plain s0/s1 mean + L comp)')):
    s[f'delta_vs_{ref}'] = s.GOAL - s.loc[key, 'GOAL']
    s[f'ci_lo_vs_{ref}'] = [np.quantile(bb[k], .025) if k in bb else np.nan for k in s.index]
    s[f'ci_hi_vs_{ref}'] = [np.quantile(bb[k], .975) if k in bb else np.nan for k in s.index]
s.to_csv(HERE + '/n112_scores.csv'); print(s.round(5).to_string())
c = pd.DataFrame(curve).pivot_table(index='w', columns='direction', values='GOAL'); c['GOAL'] = c[['b10', 'b01']].mean(axis=1)
c.to_csv(HERE + '/n112_weight_curve_fresh.csv'); print(c.round(5).to_string())
p = s.loc['PRIMARY: E10 + L comp + fresh L plain s4..s7 separate', 'GOAL']; e12 = s.loc['E12 (N110: L plain s0/s1 mean + L comp)', 'GOAL']
print(f'PRIMARY GOAL = {p:.5f} (E12 {e12:.5f}) ->', 'IMPROVED (> .7021)' if p > .7021 else ('KILLED (<= E12)' if p <= e12 + 1e-6 else 'FLAT (E12 < x <= .7021)'))
