# Origin: cc (2026-12-09, N126; E14 rebuilt with the N110 n110_score.py / N085 n085_score.py member helpers)
# Purpose: E14 per-slide / per-FOV error decomposition, null-label predictability (a5) and the combined ceiling table (c)
"""N126 (b)+(a5)+(c). Needs BSCCM_reliability_ceiling_cc.py output (BSCCM_reliability_cc.csv, derived_ref/n126_null_labels.npz).
Writes BSCCM_e14_decomp_cc.csv, BSCCM_null_predictability_cc.csv, BSCCM_ceiling_table_cc.csv, BSCCM_ceiling_summary_cc.json."""
import os, sys, glob, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
P110 = glob.glob(RES + '/N110-*/n110_score.py')[0]
src = open(P110).read(); src = src[:src.index('rows, bE8, bE10, pt = [], {}, {}, []')]
sys.argv = [P110]; ns = {'__file__': P110, '__name__': 'n110_exec'}; exec(compile(src, P110, 'exec'), ns)
members, pair, Y, M, c11, names, W = ns['members'], ns['pair'], ns['Y'], ns['M'], ns['c11'], ns['names'], ns['W_']
assert ns['B4'], 'E14 needs the B400 arm'
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); SL, FOV, ST = T['slide'], T['fov'], T['stained']
SN = T['slide_names'].astype(str)
NL = np.load(W + '/derived_ref/n126_null_labels.npz')
REL = pd.read_csv(HERE + '/BSCCM_reliability_cc.csv')
r_ = lambda a, c: float(np.corrcoef(a, c)[0, 1])


def centre(v, key):
    _, inv = np.unique(key, return_inverse=True); return v - (np.bincount(inv, weights=v) / np.bincount(inv))[inv], inv


rows, pred_rows, goal = [], [], {}
for d in ('b10', 'b01'):
    m, G = members(d); base = list(m.values())
    E14 = np.mean(base + pair('n103_cnxb', d, G) + pair('n110_cnxl', d, G) + pair('n110_cnxb4', d, G), 0)
    assert len(base) == 8
    rs = []
    for j in c11:
        k = M[G, j]; g = G[k]; y = Y[g, j].astype(float); p = E14[k, j].astype(float); rs.append(r_(p, y))
        fk = SL[g].astype(np.int64) * 100000 + FOV[g]
        yc, inv = centre(y, fk); pc, _ = centre(p, fk)
        ys, _ = centre(y, SL[g]); ps, _ = centre(p, SL[g])
        cal = np.empty_like(p)
        for s in np.unique(SL[g]):
            q = SL[g] == s; A = np.c_[np.ones(q.sum()), p[q]]; cal[q] = A @ np.linalg.lstsq(A, y[q], rcond=None)[0]
        A = np.c_[np.ones(len(p)), p]; res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        fm = lambda v: float(np.var((np.bincount(inv, weights=v) / np.bincount(inv))[inv]) / np.var(v))
        row = dict(target=names[j], direction=d, n=int(k.sum()), n_slides=len(np.unique(SL[g])), n_fov=len(np.unique(fk)),
                   r_pooled=rs[-1], r_within_slide=r_(ps, ys), r_slide_affine_oracle=r_(cal, y), r_within_fov=r_(pc, yc),
                   fov_share_var_Y=fm(y), fov_share_var_resid=fm(res), fov_share_var_pred=fm(p))
        for s in np.unique(SL[g]):
            q = SL[g] == s; row[f'r_slide_{SN[s].split("/")[-1]}'] = r_(p[q], y[q]); row[f'sdY_slide_{SN[s].split("/")[-1]}'] = float(y[q].std())
        rows.append(row)
        # (a5) does E14 predict the NULL label on unstained eval cells of the test draw?
        dr = 0 if d == 'b10' else 1; Gn, nul = NL[f'{names[j]}|{dr}|G'], NL[f'{names[j]}|{dr}|null']
        u = ~ST[G]; gu = G[u]; pos = pd.Index(Gn).get_indexer(gu); ok = pos >= 0
        pred_rows.append(dict(target=names[j], direction=d, n_unstained_eval=int(ok.sum()),
                              r_E14_vs_null=r_(E14[u][ok, j], nul[pos[ok]]),
                              sd_E14_on_unstained_over_sd_E14_on_stained=float(E14[u][ok, j].std() / p.std())))
    goal[d] = float(np.mean(rs))
print('E14 GOAL', goal, 'mean', np.mean(list(goal.values())))
assert abs(np.mean(list(goal.values())) - .70325) < 5e-5, 'E14 does not reproduce N110 .70325'
D = pd.DataFrame(rows); D.to_csv(HERE + '/BSCCM_e14_decomp_cc.csv', index=False)
Pn = pd.DataFrame(pred_rows); Pn.to_csv(HERE + '/BSCCM_null_predictability_cc.csv', index=False)
C = D[['target', 'direction', 'r_pooled', 'r_within_slide', 'r_slide_affine_oracle', 'r_within_fov']].merge(
    REL[['target', 'direction', 'reliability', 'r_max', 'r_max_null_nodetrend', 'r_max_null_split2', 'r_max_delta_method']], on=['target', 'direction'])
C = C.merge(Pn[['target', 'direction', 'r_E14_vs_null']], on=['target', 'direction'])
C['E14_over_rmax'] = C.r_pooled / C.r_max
C.to_csv(HERE + '/BSCCM_ceiling_table_cc.csv', index=False)
S = dict(E14_GOAL=float(np.mean(list(goal.values()))), E14_by_direction=goal,
         implied_max_GOAL_primary=float(C.r_max.mean()), implied_max_GOAL_null_nodetrend=float(C.r_max_null_nodetrend.mean()),
         implied_max_GOAL_null_split2=float(C.r_max_null_split2.mean()), implied_max_GOAL_delta_method=float(C.r_max_delta_method.mean()),
         mean_E14_over_rmax=float(C.E14_over_rmax.mean()), E14_within_slide_GOAL=float(C.r_within_slide.mean()),
         E14_slide_affine_oracle_GOAL=float(C.r_slide_affine_oracle.mean()), E14_within_fov_GOAL=float(C.r_within_fov.mean()),
         n_cells_rmax_below_80=int((C.r_max < .8).sum()))
json.dump(S, open(HERE + '/BSCCM_ceiling_summary_cc.json', 'w'), indent=1)
pd.set_option('display.width', 250); print(D.round(3).to_string()); print(Pn.round(3).to_string()); print(C.round(3).to_string()); print(json.dumps(S, indent=1))
