"""N100 pre-registered score: single-model GOAL (common-11, v10, mean of both directions) of the field-balanced arm vs the archived
control n051_v10_base (same recipe, seed, rows, steps). Bar: >= control + .0054; kill: < control + .0027. Writes n100_scores.csv."""
import numpy as np, pandas as pd
W = '/hnvme/workspace/v181bb10-bsccm'; T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); Y, M = T['Y'], T['mask']
names = [str(n) for n in T['names']]; c11 = [j for j, n in enumerate(names[:12]) if 'CD123/HLA' not in n]
def score(run, d):
    z = np.load(f'{W}/runs/{run}_{d}/eval_preds.npz'); P, G = z['P'], z['G']
    r = {names[j]: np.corrcoef(P[M[G, j], j], Y[G[M[G, j]], j])[0, 1] for j in c11}; return np.mean(list(r.values())), r
rows = []
for arm, run in (('control n051_v10_base', 'n051_v10_base'), ('field-balanced', 'n100_fb')):
    g = {d: score(run, d) for d in ('b10', 'b01')}
    rows.append(dict(arm=arm, b10=g['b10'][0], b01=g['b01'][0], GOAL=(g['b10'][0] + g['b01'][0]) / 2, **{f'{k} {d}': v for d in g for k, v in g[d][1].items()}))
df = pd.DataFrame(rows); df.to_csv(__file__.replace('n100_score.py', 'n100_scores.csv'), index=False)
print(df[['arm', 'b10', 'b01', 'GOAL']].round(4).to_string(index=False))
c, f = df.GOAL.iloc[0], df.GOAL.iloc[1]
print('delta %.4f -> %s' % (f - c, 'PASS' if f >= c + .0054 else ('KILL' if f < c + .0027 else 'FLAT (between kill and bar)')))
t = df.drop(columns=['arm', 'b10', 'b01', 'GOAL']).T; t.columns = ['control', 'fb']; t['delta'] = t.fb - t.control; print(t.round(3).sort_values('delta').to_string())
