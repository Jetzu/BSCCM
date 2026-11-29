"""N099 teacher: E8 (N085 member definition) predictions on the SOURCE-draw training rows of each direction.
Singles from the N098 features.npz dumps (P of is_eval==0 rows), pooled targets of composite members from the panel models'
train_preds.npz (--dump-train-preds). Writes /hnvme/workspace/v181bb10-bsccm/runs/n099/teacher_<d>.npz (P, G, names)."""
import numpy as np, os
W = '/hnvme/workspace/v181bb10-bsccm/runs/'; os.makedirs(W + 'n099', exist_ok=True)
names = [str(n) for n in np.load('/hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz', allow_pickle=True)['names']]
pooled3 = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD45', 'grp:CD16')]
def single(r):
    z = np.load(W + r + '/features.npz'); tr = z['is_eval'] == 0; return z['P'][tr], z['G'][tr]
def panel(r):
    z = np.load(W + r + '/train_preds.npz'); return z['P'], z['G']
def comp(tp, pa):
    (P, G), (Q, H) = single(tp), panel(pa); assert np.array_equal(G, H), (tp, pa); P = P.copy(); P[:, pooled3] = Q[:, pooled3]; return P, G
for d in ('b10', 'b01'):
    m = {}
    for r in ('n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland'): m[r] = single(f'{r}_{d}')
    m['comp_base'] = [comp(f'n063_tpfov_s{s}_{d}', f'n063_panel_s{s}_{d}') for s in (2, 3)]
    m['comp_z2'] = comp(f'n065_tpfov_z2_{d}', f'n065_panel_z2_{d}'); m['comp_cyto'] = comp(f'n065_tpfov_cyto_{d}', f'n065_panel_cyto_{d}')
    plain = ('n085_cnxs120_plain_s0_b10', 'n085_cnxs120_plain_s1_b10') if d == 'b10' else ('n083_cnxs120_s0_b01', 'n084_cnxs120_s1_b01')
    m['cnxs_plain'] = [single(r) for r in plain]; m['cnxs_comp'] = comp(f'n085_cnxs120_tpfov_s0_{d}', f'n085_cnxs120_panel_s0_{d}')
    G0 = m['n048_v9_base'][1]; mem = []
    for k, v in m.items():
        v = v if isinstance(v, list) else [v]
        for P, G in v: assert np.array_equal(G, G0), (d, k)
        mem.append(np.mean([P for P, _ in v], 0))
    E8 = np.mean(mem, 0).astype(np.float32); assert np.isfinite(E8).all() and len(mem) == 8
    np.savez(W + f'n099/teacher_{d}.npz', P=E8, G=G0, names=np.array(names)); print(d, 'teacher rows', len(G0), 'members', len(mem), flush=True)
