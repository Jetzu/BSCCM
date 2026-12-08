"""N102 AB check 4 (descriptive, post hoc): is CD19's E8 dilution a seed fluke or a head-type (plain vs tpfov composite) effect?
Per-seed ConvNeXt-S plain CD19; E8 variants where SINGLE targets average only plain-head members."""
import numpy as np, pandas as pd
W = '/hnvme/workspace/v181bb10-bsccm'
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); Y, M = T['Y'], T['mask']; names = [str(n) for n in T['names']]
c11 = [j for j, n in enumerate(names[:12]) if 'CD123/HLA' not in n]; pooled = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD45', 'grp:CD16')]
singles = [j for j in c11 if j not in pooled]
pool = {d: dict(np.load(f'/tmp/n102_ab/pool_{d}.npz')) for d in ('b10', 'b01')}
def r_of(P, d, j):
    G = pool[d]['G']; k = M[G, j]; return np.corrcoef(P[k, j], Y[G[k], j])[0, 1]
out = []
for d, runs in (('b10', ('n085_cnxs120_plain_s0', 'n085_cnxs120_plain_s1', 'n085_cnxs120_tpfov_s0')), ('b01', ('n083_cnxs120_s0', 'n084_cnxs120_s1', 'n085_cnxs120_tpfov_s0'))):
    for r in runs:
        z = np.load(f'{W}/runs/{r}_{d}/eval_preds.npz'); assert np.array_equal(z['G'], pool[d]['G'])
        out.append(dict(dir=d, run=r, **{names[j]: r_of(z['P'], d, j) for j in singles}))
seeds = pd.DataFrame(out); seeds.to_csv('/tmp/n102_ab/ab_cnxs_seeds.csv', index=False, float_format='%.4f'); print(seeds.round(3).to_string(index=False))
K8 = ['n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland', 'comp_base', 'comp_z2', 'comp_cyto', 'cnxs_plain', 'cnxs_comp']
PLAIN = ['n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland', 'cnxs_plain']; COMP = ['comp_base', 'comp_z2', 'comp_cyto', 'cnxs_comp']
V = {'E8': (K8, K8), 'singles from 4 plain, pooled from 8': (PLAIN, K8), 'singles from 4 composite, pooled from 8': (COMP, K8),
     'singles from 4 plain + n099, pooled from 8': (PLAIN + ['n099_student'], K8)}
rows = []
for v, (ks, kp) in V.items():
    g = {}
    for d in ('b10', 'b01'):
        P = np.mean([pool[d][x] for x in ks], 0); Pp = np.mean([pool[d][x] for x in kp], 0); P[:, pooled] = Pp[:, pooled]
        g[d] = np.mean([r_of(P, d, j) for j in c11]); g[d + '_CD19'] = r_of(P, d, names.index('single:CD19'))
    rows.append(dict(variant=v, b10=g['b10'], b01=g['b01'], GOAL=(g['b10'] + g['b01']) / 2, CD19_b10=g['b10_CD19'], CD19_b01=g['b01_CD19']))
df = pd.DataFrame(rows); df.to_csv('/tmp/n102_ab/ab_plain_vs_comp_singles.csv', index=False, float_format='%.5f'); print(df.round(4).to_string(index=False))
