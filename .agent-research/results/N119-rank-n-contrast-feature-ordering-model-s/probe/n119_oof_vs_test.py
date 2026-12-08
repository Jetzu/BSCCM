"""Held-out SOURCE (split-2, never trained: N114 ho2 OOF) vs TEST-draw within-lineage r of the same ConvNeXt-L model, per target
(lineage gate = argmax of the model's own predicted grp:CD3/CD19/CD56, grp:CD16, single:CD14). Separates in-distribution generalisation
from the cross-draw shift. Descriptive."""
import numpy as np, pandas as pd, os, sys
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__)); d = sys.argv[1]
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); names = [str(n) for n in T['names']]; Yall, Mall = T['Y'], T['mask']
gi = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; r_ = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 30 else np.nan
R = f'{W}/runs/n114_cnxl_plain_s0_ho2_{d}'; o = np.load(R + '/oof_preds.npz'); e = np.load(R + '/eval_preds.npz')
print('eval_preds keys', e.files)
out = []
for nm, P, G in (('source_heldout', o['P'], o['G']), ('test_draw', e['P'], e['G'])):
    cls = np.argmax(P[:, gi], 1)
    for t in ('single:HLA-DR', 'single:CD19', 'single:CD3', 'single:CD56', 'single:CD123', 'single:CD45', 'grp:CD45', 'grp:CD3/CD19/CD56'):
        j = names.index(t); m = Mall[G, j]
        row = dict(direction=d, set=nm, target=t, n_all=int(m.sum()), r_all=r_(P[m, j], Yall[G[m], j]))
        for c, lin in enumerate(('lymph', 'gran', 'mono')):
            k = m & (cls == c); row[f'n_{lin}'] = int(k.sum()); row[f'r_{lin}'] = r_(P[k, j], Yall[G[k], j])
        out.append(row)
df = pd.DataFrame(out); df.round(4).to_csv(f'{HERE}/n119_oof_vs_test_{d}.csv', index=False)
print(df[['set', 'target', 'n_all', 'r_all', 'n_lymph', 'r_lymph', 'r_gran', 'r_mono']].round(3).to_string(index=False))
