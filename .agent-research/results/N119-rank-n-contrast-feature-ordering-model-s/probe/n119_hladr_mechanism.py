"""Within gated lymphocytes of each test draw: r of the HLA-DR LABEL with each model's predicted heads (HLA-DR, CD19, CD3, CD56, CD123,
grp:CD3/CD19/CD56). Models: inductive (n110 L plain s0 from the other draw), both-draw reference n106_ref_fov_s0 (saw labels of both
draws; never a member), and the N114 ho2 OOF (held-out SOURCE cells, draw 0) for the source-side relation. Descriptive."""
import numpy as np, pandas as pd, os
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__))
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); names = [str(n) for n in T['names']]; Yall, Mall = T['Y'], T['mask']
gi = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; r_ = lambda a, b: np.corrcoef(a, b)[0, 1]
H = ['single:HLA-DR', 'single:CD19', 'single:CD3', 'single:CD56', 'single:CD123', 'single:CD45', 'grp:CD3/CD19/CD56']; jl = names.index('single:HLA-DR')
ref = np.load(f'{W}/runs/n106_ref_fov_s0/eval_preds.npz'); pos_ref = {g: i for i, g in enumerate(ref['G'])}
out = []
def add(tag, draw, P, G):
    k = Mall[G, jl] & (T['batch'][G] == draw)
    cls_ref = np.argmax(ref['P'][[pos_ref[g] for g in G[k]]][:, gi], 1) if all(g in pos_ref for g in G[k]) else np.argmax(P[k][:, gi], 1)
    kk = np.where(k)[0][cls_ref == 0]; y = Yall[G[kk], jl]
    out.append(dict(model=tag, draw=draw, n_lymph=len(kk), **{f'r_label_vs_pred_{h.replace("single:", "")}': r_(P[kk, names.index(h)], y) for h in H}))
e = np.load(f'{W}/runs/n110_cnxl_plain_s0_b01/eval_preds.npz'); add('inductive L (train draw 0)', 1, e['P'], e['G'])
e = np.load(f'{W}/runs/n110_cnxl_plain_s0_b10/eval_preds.npz'); add('inductive L (train draw 1)', 0, e['P'], e['G'])
for dr in (0, 1): add('reference both draws', dr, ref['P'], ref['G'])
o = np.load(f'{W}/runs/n114_cnxl_plain_s0_ho2_b01/oof_preds.npz'); add('held-out source L (train draw 0)', 0, o['P'], o['G'])
df = pd.DataFrame(out); df.round(4).to_csv(f'{HERE}/n119_hladr_mechanism.csv', index=False); print(df.round(3).T.to_string())
