"""N117 PRE-REGISTERED scorer (item Plan 2026-12-08 12:22:43 CET; written before the N117 run finished).
PRIMARY (screen): single b01 GOAL of n117_cnxl_plain_wcls0_s0_b01 > .6798 (= .6704 + 2 x .0047, 8 L plain seeds on b01, N112).
Kill: single b01 <= .6704. Secondary: paired vs control n110_cnxl_plain_s0_b01; per target (HLA-DR, grp:CD45, CD19, CD56, CD123);
E12 with the L plain s0 b01 member replaced (b10 side unchanged: w_cls has no effect without draw-0 gates) -> two-direction GOAL.
Provenance: run complete; args == n110_cnxl_plain_s0_b01 except out, w_cls (0); other new options at default."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = (ns[k] for k in ('L', 'comp', 'members', 'score', 'M', 'Y', 'c11', 'names', 'W'))
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; run = 'n117_cnxl_plain_wcls0_s0_b01'
assert os.path.exists(R + run + '/result.json'), (run, 'incomplete')
a = json.load(open(R + run + '/result.json'))['args']; t = json.load(open(R + 'n110_cnxl_plain_s0_b01/result.json'))['args']
assert float(a['w_cls']) == 0 and float(t['w_cls']) > 0, (a['w_cls'], t['w_cls'])
diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'w_cls'}
assert all(a.get(k) in (None, '', 0, 0.0, -1, '3') for k in diff if k not in t), sorted(diff); assert not (diff & set(t)), sorted(diff & set(t))
rows, per_t = [], []
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f'n110_cnxl_plain_s{s}', d)['P'] for s in (0, 1)]; lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    new = L('n117_cnxl_plain_wcls0_s0', d) if d == 'b01' else L('n110_cnxl_plain_s0', d); assert np.array_equal(new['G'], G)
    sets = {'E12': np.mean(base + b + [np.mean(lp, 0), lc], 0), 'E12, L plain s0 -> w_cls 0 (b01)': np.mean(base + b + [np.mean([new['P'], lp[1]], 0), lc], 0),
            'single L plain s0 (control)': lp[0], 'single w_cls 0 (b01; b10 = control)': new['P']}
    for k_, P in sets.items():
        rows.append(dict(set=k_, direction=d, GOAL=score(P, G)[0]))
        for j in c11: per_t.append(dict(set=k_, direction=d, target=names[j], r=np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1]))
df = pd.DataFrame(rows); s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False); s['GOAL'] = s[['b10', 'b01']].mean(1)
assert np.isfinite(s.values).all(); s.round(5).to_csv(f'{HERE}/n117_scores.csv'); pt = pd.DataFrame(per_t); pt.to_csv(f'{HERE}/n117_per_target.csv', index=False)
print(s.round(5).to_string())
print(pt[(pt.direction == 'b01') & pt.set.str.startswith('single')].pivot_table(index='target', columns='set', values='r').round(3).to_string())
x = s.loc['single w_cls 0 (b01; b10 = control)', 'b01']; v = 'PASS (screen)' if x > .6798 else ('KILL' if x <= .6704 else 'FLAT')
print(f'PRIMARY single b01 GOAL = {x:.5f} (bar .6798; control {s.loc["single L plain s0 (control)", "b01"]:.5f}) -> {v}')
