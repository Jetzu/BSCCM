from pathlib import Path
import numpy as np
import pandas as pd

results = Path('../../../')
def csv(pattern):
    return pd.read_csv(next(results.glob(pattern)))

x = pd.read_csv('../../n113_per_target.csv').pivot(index='target', columns=['set','direction'], values='r')
a = x['all19']
g = x.mean(axis=0).groupby(level=0).mean()
d = a-x['E8']
print('point GOAL:', dict(g), 'delta:', g.all19-g.E8, 'bar minus all19:', .7021-g.all19)
print('CD19 fraction of net gain:', d.loc['single:CD19'].sum()/d.sum().sum())
print('per-target deltas:\n', d)
print('literal b01=b10:', a.b10.mean(), 'one-sided max:', (a.b10.mean()+a.max(axis=1).mean())/2)

src = next(results.glob('N085-*/n085_score.py')).read_text().split('SETS = {')[0]
exec(src)
for direction in ('b10','b01'):
    m, G = members(direction)
    ref = []
    for seed in (0,1):
        with np.load(f'{W}/runs/n106_ref_fov_s{seed}/eval_preds.npz') as z:
            ix = {g:i for i,g in enumerate(z['G'])}
            ref.append(z['P'][[ix[g] for g in G]])
    p = np.mean(ref, axis=0)
    print(direction, 'N106 reference, E8:', score(p,G)[0], score(np.mean(list(m.values()),axis=0),G)[0])
    for marker in ('single:CD19', 'single:HLA-DR','grp:CD45'):
        j = names.index(marker)
        k = M[G,j]
        print(marker, np.corrcoef(p[k,j],Y[G[k],j])[0,1])

for pattern in ('N103-*/n103_scores.csv', 'N104-*/n104_scores.csv', 'N110-*/n110_scores_interim.csv',
                'N111-*/n111_scores.csv', 'N112-*/n112_scores.csv'):
    s = csv(pattern)
    print(pattern, s.iloc[:min(6,len(s)),:4].to_string(index=False))
s = csv('N105-*/n105_scores.csv').set_index('arm')
b10 = s.mean(axis=1)
b01 = csv('N106-*/n106_scores.csv').query("direction=='b01' and arm=='n051 single (inductive)'").GOAL_dir.iloc[0]
print('N105 b10:', list(b10), 'GOAL:', list((b10+b01)/2), 'target deltas:', dict(s.iloc[1]-s.iloc[0]))
s = csv('N107-*/n107_scores.csv').groupby('arm').GOAL_dir.mean()
print('N107 test-time joint swap:', s.iloc[1]-s.iloc[0])
