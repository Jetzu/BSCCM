import glob, numpy as np, sys
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names = (ns[k] for k in ('L', 'comp', 'members', 'M', 'Y', 'names'))
z = np.load(sys.argv[1], allow_pickle=True); print(z['arms'], z['pixels'], list(z['names']))
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    A = np.mean(base + b + [lc] + lp, 0); pos = {g: i for i, g in enumerate(G)}
    for t in ('single:CD19', 'single:HLA-DR', 'single:CD3'):
        j = list(names).index(t); k = list(z['names']).index(t)
        sel = np.where(z['mask'][:, k] & np.isin(z['rows'], G) & M[z['rows'], j])[0]
        p = A[[pos[r] for r in z['rows'][sel]], j]
        print(d, t, len(sel), 'v10 %.3f reg %.3f rev %.3f' % (np.corrcoef(p, Y[z['rows'][sel], j])[0, 1], np.corrcoef(p, z['Y'][sel, 0, 0, k])[0, 1], np.corrcoef(p, z['Y'][sel, 1, 0, k])[0, 1]))
print('--- within-FOV (FOV-centred) Pearson, all-19 ensemble; v10 / registered / reversed; plus label-label r(v10, reg)')
import pandas as pd
out = []
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    A = np.mean(base + b + [lc] + lp, 0); pos = {g: i for i, g in enumerate(G)}
    for t in ('single:CD19', 'single:CD56', 'single:HLA-DR', 'single:CD3', 'single:CD45', 'single:CD16', 'single:CD14', 'single:CD123'):
        j = list(names).index(t); k = list(z['names']).index(t)
        sel = np.where(z['mask'][:, k] & np.isin(z['rows'], G) & M[z['rows'], j])[0]
        if len(sel) < 100: continue
        p = A[[pos[r] for r in z['rows'][sel]], j]; f = z['fov'][sel] * 1000 + z['slide'][sel]
        cen = lambda v: v - pd.Series(v).groupby(f).transform('mean').values
        yv, yr, yx = Y[z['rows'][sel], j], z['Y'][sel, 0, 0, k], z['Y'][sel, 1, 0, k]
        r = lambda a, b_: np.corrcoef(a, b_)[0, 1]
        out.append(dict(dir=d, target=t, n=len(sel), r_v10=r(p, yv), r_reg=r(p, yr), w_v10=r(cen(p), cen(yv)), w_reg=r(cen(p), cen(yr)), w_rev=r(cen(p), cen(yx)), lab_v10_reg=r(yv, yr)))
o = pd.DataFrame(out).round(3); print(o.to_string(index=False)); o.to_csv('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/n118_within_fov_check.csv', index=False)
