"""N116 lineage gate on SOURCE rows (pre-registered): class = argmax of the in-sample predicted (grp:CD3/CD19/CD56, grp:CD16, single:CD14)
heads of n110_cnxl_plain_s0_<d> (train_preds.npz). Writes rows_<lin>_<d>.npy (global row ids) and gate_counts.csv incl. the specialist
epochs = min(40, round(10 x N_source / N_lineage))."""
import os, numpy as np, pandas as pd
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__)); T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True)
names = [str(n) for n in T['names']]; idx = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; SRC = {'b10': 1, 'b01': 0}
rows = []
for d in ('b10', 'b01'):
    z = np.load(f'{W}/runs/n110_cnxl_plain_s0_{d}/train_preds.npz'); P, G = z['P'], z['G']
    assert (T['batch'][G] == SRC[d]).all() and len(np.unique(G)) == len(G)
    cls = np.argmax(P[:, idx], 1)
    for c, lin in enumerate(('lymph', 'gran', 'mono')):
        r = np.sort(G[cls == c]); np.save(f'{HERE}/rows_{lin}_{d}.npy', r.astype(np.int64))
        rows.append(dict(direction=d, lineage=lin, n=len(r), n_source=len(G), frac=len(r) / len(G), epochs=int(min(40, round(10 * len(G) / len(r))))))
df = pd.DataFrame(rows); df.to_csv(f'{HERE}/gate_counts.csv', index=False); print(df.to_string(index=False))
