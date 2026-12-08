"""N102 AB check 3: per-cell ensemble-size asymptote (a + b/k over all E8 subsets) -> which cells still have member-variance headroom;
scenario table: which per-cell improvements would lift GOAL past .70 / .7021. Descriptive (test labels)."""
import numpy as np, pandas as pd, itertools
W = '/hnvme/workspace/v181bb10-bsccm'
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); Y, M = T['Y'], T['mask']; names = [str(n) for n in T['names']]
c11 = [j for j, n in enumerate(names[:12]) if 'CD123/HLA' not in n]
K8 = ['n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland', 'comp_base', 'comp_z2', 'comp_cyto', 'cnxs_plain', 'cnxs_comp']
pool = {d: dict(np.load(f'/tmp/n102_ab/pool_{d}.npz')) for d in ('b10', 'b01')}
rows = []
for d in ('b10', 'b01'):
    G = pool[d]['G']
    for j in c11:
        k = M[G, j]; y = Y[G[k], j]; Xm = {x: pool[d][x][k, j] for x in K8}
        ks, means = [], []
        for n in range(1, 9):
            rs = [np.corrcoef(np.mean([Xm[x] for x in sub], 0), y)[0, 1] for sub in itertools.combinations(K8, n)]
            ks.append(n); means.append(np.mean(rs))
        a, b = np.linalg.lstsq(np.c_[np.ones(8), 1 / np.array(ks)], np.array(means), rcond=None)[0]
        rows.append(dict(dir=d, target=names[j], mean_single=means[0], E8=means[-1], asymptote=a, headroom_inf=a - means[-1]))
df = pd.DataFrame(rows); df.to_csv('/tmp/n102_ab/ab_percell_asymptote.csv', index=False, float_format='%.4f')
print(df.round(4).to_string(index=False)); print('sum headroom_inf/22 = %.4f GOAL' % (df.headroom_inf.sum() / 22))
pc = pd.read_csv('/tmp/n102_ab/ab_percell.csv'); goal = pc.E8.mean()
def cell(d, t): return pc[(pc.dir == d) & (pc.target == t)].E8.iloc[0]
sc = [
 ('CD19 both dirs at cnxs_plain level (.382/.403; best single member in BOTH directions)', (pc[pc.target == 'single:CD19'].cnxs_plain - pc[pc.target == 'single:CD19'].E8).sum()),
 ('CD19 both dirs +.036 (alone reaches .70)', .036 * 2),
 ('b01 HLA-DR to in-distribution n039 level .580 (N095 ab_indist_vs_e8.csv)', .5802 - cell('b01', 'single:HLA-DR')),
 ('b01 HLA-DR to b10 E8 level .520', cell('b10', 'single:HLA-DR') - cell('b01', 'single:HLA-DR')),
 ('b01 grp:CD45 scored on rep1 only (.884; re-base, N095)', .8841 - cell('b01', 'grp:CD45')),
 ('b01 grp:CD45 to in-distribution .708', .7075 - cell('b01', 'grp:CD45')),
 ('all 22 cells +.0033 (uniform)', .0033 * 22),
 ('rare-marker trio CD19/CD123/CD56 +.03 in both directions', .03 * 6),
]
out = pd.DataFrame([dict(scenario=s, sum_gain=g, GOAL=goal + g / 22) for s, g in sc]); out.to_csv('/tmp/n102_ab/ab_scenarios.csv', index=False, float_format='%.4f')
print(out.round(4).to_string(index=False))
c = out.set_index('scenario').sum_gain
print('CD19@cnxs_plain + b01 HLA-DR@b10 level -> GOAL %.4f' % (goal + (c.iloc[0] + c.iloc[3]) / 22))
