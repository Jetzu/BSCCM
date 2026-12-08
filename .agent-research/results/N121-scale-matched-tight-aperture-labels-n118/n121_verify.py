"""Claude's first-hand check of the N121 PRIMARY QC (independent code): between-FOV share and within-predicted-lymphocyte separation
AUROC (released positive examples vs unselected), v10 vs N121 registered full-aperture labels, GOAL cells. Lymph gate = argmax of the
all-19 ensemble's (grp:CD3/CD19/CD56, grp:CD16, single:CD14) heads (Codex used the N113 three-head proxy; small differences expected)."""
import glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.stats import mannwhitneyu
HERE = os.path.dirname(os.path.abspath(__file__))
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, names = (ns[k] for k in ('L', 'comp', 'members', 'M', 'Y', 'names'))
z = np.load(HERE + '/codex/sample/labels.npz', allow_pickle=True); zn = list(z['names'])
sm = pq.read_table('/hnvme/workspace/v181bb10-bsccm/bsccm_sm.parquet', columns=['global_index'] + [f'selection_example_{m}_positive_cells_batch_{b}' for m in ('CD19', 'CD56', 'HLA-DR', 'CD3') for b in (0, 1)]).to_pandas().set_index('global_index')
gi = [list(names).index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]
def fov_share(v, g): s = pd.Series(v).groupby(g).transform('mean').values; return ((s - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
def auc(pos, neg): return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))
out = []
for d, b in (('b10', 0), ('b01', 1)):
    m, G = members(d); base = list(m.values())
    bb = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    A = np.mean(base + bb + [comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]] + lp, 0); pos = {g: i for i, g in enumerate(G)}
    for mk in ('CD19', 'CD56', 'HLA-DR', 'CD3'):
        t = f'single:{mk}'; j = list(names).index(t); k = zn.index(t)
        sel = np.where(z['mask'][:, k] & np.isin(z['rows'], G) & M[z['rows'], j])[0]; rows = z['rows'][sel]
        f = z['fov'][sel] * 1000 + z['slide'][sel]; yv, yn = Y[rows, j], z['Y'][sel, 0, 0, k]
        lym = np.argmax(A[[pos[r] for r in rows]][:, gi], 1) == 0
        flag = sm.loc[rows, f'selection_example_{mk}_positive_cells_batch_{b}'].fillna(False).astype(bool).values
        p_, n_ = lym & flag, lym & ~flag
        out.append(dict(dir=d, marker=mk, n=len(sel), fov_v10=fov_share(yv, f), fov_n121=fov_share(yn, f), n_pos_lymph=int(p_.sum()), n_neg_lymph=int(n_.sum()),
                        auc_v10=auc(yv[p_], yv[n_]) if p_.sum() > 2 else np.nan, auc_n121=auc(yn[p_], yn[n_]) if p_.sum() > 2 else np.nan))
o = pd.DataFrame(out).round(4); print(o.to_string(index=False)); o.to_csv(HERE + '/n121_verify.csv', index=False)
