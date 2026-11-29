"""N099 pre-registered score. PRIMARY: GOAL(E8 + student, 9 equal members) > .7021; kill <= .6967. Secondary: student alone vs
n051_v10_base. E8 member definition imported verbatim from N085 (members(), score()). Writes n099_scores.csv."""
import os, sys, importlib.util, numpy as np, pandas as pd
src = open('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py').read(); src = src[:src.index('SETS = {')]          # definitions only (no scoring side effects)
ns = {}; exec(compile(src, '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py', 'exec'), ns)
L, score, members = ns['L'], ns['score'], ns['members']
rows = []
for name, use in (('E8 (N085 record)', 'e8'), ('E8 + student (PRIMARY)', 'e9'), ('student alone', 'st'), ('n051_v10_base (control)', 'ctl')):
    g, mm = [], []
    for d in ('b10', 'b01'):
        m, G = members(d); st = L('n099_student', d); assert np.array_equal(st['G'], G)
        P = {'e8': lambda: np.mean(list(m.values()), 0), 'e9': lambda: np.mean(list(m.values()) + [st['P']], 0),
             'st': lambda: st['P'], 'ctl': lambda: L('n051_v10_base', d)['P']}[use]()
        a, b = score(P, G); g.append(a); mm.append(b)
    rows.append(dict(set=name, b10=g[0], b01=g[1], GOAL=np.mean(g), MM3=np.mean(mm)))
df = pd.DataFrame(rows).round(4); df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'n099_scores.csv'), index=False); print(df.to_string(index=False))
e = df[df.set.str.contains('PRIMARY')].GOAL.iloc[0]; print('PRIMARY %.4f -> %s (bar .7021, kill <= .6967)' % (e, 'IMPROVED' if e > .7021 else ('KILL' if e <= .6967 else 'FLAT')))
