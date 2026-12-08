"""Within-lineage r on the GOAL cells of each test draw: N106 both-draw reference (saw the other draw's training-split labels; never a
member) vs inductive single models (n110 L plain s0, n051 v10 base). Descriptive: is the within-lymph HLA-DR collapse an image/label
shift (reference recovers it) or label noise in that draw (reference also fails)?"""
import numpy as np, pandas as pd, os, json
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__))
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); names = [str(n) for n in T['names']]; Yall, Mall = T['Y'], T['mask']
gi = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; r_ = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 30 else np.nan
for r in ('n106_ref_fov_s0',): print(r, json.load(open(f'{W}/runs/{r}/result.json'))['args'].get('protocol'))
out = []
for run in ('n106_ref_fov_s0', 'n106_ref_fov_s1', 'n109_matched_fov_s0', 'n110_cnxl_plain_s0_b10', 'n110_cnxl_plain_s0_b01', 'n051_v10_base_b10', 'n051_v10_base_b01'):
    e = np.load(f'{W}/runs/{run}/eval_preds.npz'); P, G = e['P'], e['G']
    for draw in (0, 1):
        k0 = (T['batch'][G] == draw) & (T['split'][G] == 2)
        if k0.sum() < 1000: continue
        cls = np.argmax(P[:, gi], 1)
        for t in ('single:HLA-DR', 'single:CD19', 'single:CD123', 'grp:CD45', 'single:CD3'):
            j = names.index(t); m = k0 & Mall[G, j]
            if m.sum() < 100: continue
            out.append(dict(run=run, test_draw=draw, target=t, r_all=r_(P[m, j], Yall[G[m], j]), r_lymph=r_(P[m & (cls == 0), j], Yall[G[m & (cls == 0)], j]),
                            r_gran=r_(P[m & (cls == 1), j], Yall[G[m & (cls == 1)], j]), n_lymph=int((m & (cls == 0)).sum())))
df = pd.DataFrame(out); df.round(4).to_csv(f'{HERE}/n119_ref_within_lymph.csv', index=False)
print(df.pivot_table(index=['test_draw', 'target'], columns='run', values='r_lymph').round(3).to_string())
print(df.pivot_table(index=['test_draw', 'target'], columns='run', values='r_all').round(3).to_string())
