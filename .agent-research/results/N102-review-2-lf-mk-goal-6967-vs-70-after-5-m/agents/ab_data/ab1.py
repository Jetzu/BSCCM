"""N102 assumption breaker, check 1: per-cell table, leave-one-target-out, required gains, ensemble-size scaling.
Descriptive only (scores on test-draw labels). Writes /tmp/n102_ab/ab_*.csv"""
import numpy as np, pandas as pd, itertools
W = '/hnvme/workspace/v181bb10-bsccm'
src = open('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py').read()
exec(src.split("SETS = {")[0])  # Y, M, names, c11, pooled, L, comp, members, score
K8 = ['n048_v9_base', 'n048_v9_zoom2', 'n053_cytoland', 'comp_base', 'comp_z2', 'comp_cyto', 'cnxs_plain', 'cnxs_comp']
EXTRA = {'n099_student': 'n099_student', 'n100_fb': 'n100_fb', 'n101_morph': 'n101_morph', 'n051_ctrl': 'n051_v10_base'}
T2 = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); slide = T2['slide']; sn = [str(s) for s in T2['slide_names']]
def rj(P, G, j, rows=None):
    k = M[G, j] if rows is None else (M[G, j] & rows)
    return np.corrcoef(P[k, j], Y[G[k], j])[0, 1]
pool = {}
for d in ('b10', 'b01'):
    m, G = members(d)
    for k, r in EXTRA.items():
        z = L(r, d); assert np.array_equal(z['G'], G), (k, d); m[k] = z['P']
    m['E8'] = np.mean([m[k] for k in K8], 0)
    pool[d] = (m, G)
    np.savez(f'/tmp/n102_ab/pool_{d}.npz', G=G, **m)
# 1. per-cell table
rows = []
for d in ('b10', 'b01'):
    m, G = pool[d]
    for j in c11:
        rec = dict(dir=d, target=names[j], n=int(M[G, j].sum()))
        for k in ['E8'] + K8 + list(EXTRA): rec[k] = rj(m[k], G, j)
        rec['best_E8_member'] = max(rec[k] for k in K8); rows.append(rec)
tab = pd.DataFrame(rows); tab.to_csv('/tmp/n102_ab/ab_percell.csv', index=False, float_format='%.4f')
E = tab.E8.values; goal = E.mean(); print('GOAL E8 %.5f' % goal)
need = 22 * (.70 - goal); need2 = 22 * (.7021 - goal); print('sum of per-cell r gain needed for .70: %.4f, for .7021: %.4f' % (need, need2))
# 2. leave-one-target-out (both directions) and leave-one-cell-out
lo = []
for t in tab.target.unique():
    keep = tab.target != t
    g = np.mean([tab[keep & (tab.dir == d)].E8.mean() for d in ('b10', 'b01')]); lo.append(dict(drop=t, GOAL=g, delta=g - goal))
for i, r in tab.iterrows():
    keep = np.ones(len(tab), bool); keep[i] = False
    g = np.mean([tab[keep & (tab.dir == d).values].E8.mean() for d in ('b10', 'b01')]); lo.append(dict(drop=r.dir + ':' + r.target, GOAL=g, delta=g - goal))
lo = pd.DataFrame(lo).sort_values('delta', ascending=False); lo.to_csv('/tmp/n102_ab/ab_leave_out.csv', index=False, float_format='%.5f')
print(lo.head(8).to_string(index=False))
# b01 pooled slides: score with rep0 or rep1 only
d = 'b01'; m, G = pool[d]; sl = slide[G]
sr = []
for j in pooled:
    for s in np.unique(sl[M[G, j]]): sr.append(dict(target=names[j], slide=sn[s], r=rj(m['E8'], G, j, sl == s), n=int((M[G, j] & (sl == s)).sum())))
sr = pd.DataFrame(sr); sr.to_csv('/tmp/n102_ab/ab_b01_pooled_by_slide.csv', index=False, float_format='%.4f'); print(sr.to_string(index=False))
# 3. required / plausible gains: each cell raised to a reference, alone
ref = []
for i, r in tab.iterrows():
    other = tab[(tab.dir != r.dir) & (tab.target == r.target)].E8.iloc[0]
    for name, val in (('other_direction_E8', other), ('best_single_any', max(r[k] for k in K8 + list(EXTRA)))):
        gain = max(val - r.E8, 0); ref.append(dict(cell=r.dir + ':' + r.target, E8=r.E8, ref=name, ref_r=val, gain=gain, GOAL_if=goal + gain / 22))
ref = pd.DataFrame(ref); ref.to_csv('/tmp/n102_ab/ab_cell_references.csv', index=False, float_format='%.5f')
for name in ('other_direction_E8', 'best_single_any'):
    s = ref[ref.ref == name]; print(name, 'all cells raised together -> GOAL %.4f' % (goal + s.gain.sum() / 22),
                                     '; top cells:', s.sort_values('gain', ascending=False).head(4)[['cell', 'gain']].round(3).values.tolist())
# 4. ensemble size scaling over E8 subsets
sc = []
for k in range(1, 9):
    gs = []
    for sub in itertools.combinations(K8, k):
        g = []
        for d in ('b10', 'b01'):
            m, G = pool[d]; g.append(score(np.mean([m[x] for x in sub], 0), G)[0])
        gs.append(np.mean(g))
    sc.append(dict(k=k, n_subsets=len(gs), GOAL_mean=np.mean(gs), GOAL_max=np.max(gs), GOAL_min=np.min(gs)))
sc = pd.DataFrame(sc); sc.to_csv('/tmp/n102_ab/ab_ensemble_size.csv', index=False, float_format='%.5f'); print(sc.to_string(index=False))
A = np.c_[np.ones(8), 1 / sc.k.values]; a, b = np.linalg.lstsq(A, sc.GOAL_mean.values, rcond=None)[0]
print('fit GOAL(k) = %.4f + %.4f/k -> asymptote (infinite members, same families) %.4f; k=16 %.4f' % (a, b, a, a + b / 16))
open('/tmp/n102_ab/ab_ensemble_size_fit.txt', 'w').write('GOAL_mean(k) = %.5f + %.5f/k ; asymptote %.5f ; k=8 fit %.5f ; k=16 %.5f\n' % (a, b, a, a + b / 8, a + b / 16))
