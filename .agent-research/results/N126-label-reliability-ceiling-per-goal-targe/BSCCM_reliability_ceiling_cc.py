# Origin: cc (2026-12-09, N126; based on make_targets_v3/v4/v5.py, N039 unmixing_maps.json and N064 n064_ceiling.py curate())
# Purpose: null-label variance of each GOAL target on unstained slides through the v10 label extraction -> reliability, r_max
"""N126 (a): null-label reliability per GOAL target x test draw (plan in notebook/items/N126-*.md, written before results).
Extraction = the labels' own per-cell aggregates (bsccm_sm.parquet): xs_c = (total_raw - background_lowess) / shading;
single markers: N039 recovered clipped-affine re-implementation of the authors' single-antibody unmixing; grp:* targets: the authors'
full_model_unmixed (released for unstained cells). v10 curation replayed (cofactor, clean split-0 z, xfit detrend, v5 per-slide z).
Null = cells of the unstained slide(s) of the same draw through the same pipeline (stained slide's calibration constants).
Writes: BSCCM_validation_cc.csv, BSCCM_reliability_cc.csv (+ null labels npz in $BSCCM_WORK/derived_ref/n126_null_labels.npz)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import json, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

W = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
MAPS = json.load(open(glob.glob(RES + '/N039-*/codex/unmixing_maps.json')[0]))['models']
CH = ['426-446', '500-550', '550-570', '585-625', '627-673', '690-']
S8 = ['CD45', 'CD123', 'CD19', 'CD56', 'CD14', 'CD16', 'HLA-DR', 'CD3']
COF = {m: (150 if m in ('CD45', 'CD16') else 500) for m in S8}   # N051 v10 rule (K030)
GRP = {9: 'CD3/CD19/CD56', 10: 'CD45', 11: 'CD16'}             # common-11 pooled targets (grp:CD123/HLA-DR/CD14 excluded)

T = dict(np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True))
sm = pd.read_parquet(W + '/bsccm_sm.parquet'); idx = pd.read_parquet(W + '/bsccm_index.parquet')
assert np.array_equal(sm.global_index.values, np.arange(len(sm))) and np.array_equal(idx.batch.values, T['batch'])
names = [str(n) for n in T['names']]; Y, Mk, sp, b, sl = T['Y'].astype(np.float64), T['mask'], T['split'], T['batch'], T['slide']
sn = T['slide_names'].astype(str); ab = idx.antibodies.values
CAL = (sp == 0) & (T['hist_row'] < 0)
XS = (sm[[f'Fluor_{c}_total_raw' for c in CH]].values - sm[[f'Fluor_{c}_background_lowess' for c in CH]].values) / \
     sm[[f'Fluor_{c}_shading' for c in CH]].values
TREND_V10 = (T['Y_v3'] - T['Y_v4']).astype(np.float64)   # frozen v10 xfit trend (stained cells)
P = idx[['fov_center_x', 'fov_center_y', 'fov_center_z', 'position_in_fov_x_pix', 'position_in_fov_y_pix']].values.astype(float)
FOLD = ((T['fov'].astype(np.int64) * 2654435761) % 2**32) % 5
UNST = {0: [s for s in range(len(sn)) if sn[s] == 'antibodies_unstained/batch_0/slide_replicate_0'],
        1: [s for s in range(len(sn)) if sn[s].startswith('antibodies_unstained/batch_1/')]}


def corr(a, c):
    ok = np.isfinite(a) & np.isfinite(c); return float(np.corrcoef(a[ok], c[ok])[0, 1])


def xfit_trend(rows, y):
    """make_targets_v4 DET='xfit' replay on the rows of ONE slide: out-of-fold HGB position trend, kept only if var drops > 1 %."""
    trend = np.zeros(len(rows)); f = FOLD[rows]
    for k in range(5):
        tr = CAL[rows] & (f != k); te = f == k
        if te.any() and (tr.sum() < 200 or np.unique(T['fov'][rows[tr]]).size < 2): return np.zeros(len(rows))
        if te.any():
            m = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)
            trend[te] = m.fit(P[rows[tr]], y[tr]).predict(P[rows[te]])
    ok = CAL[rows]
    if np.var(y[ok] - trend[ok] + trend[ok].mean()) / np.var(y[ok]) > 0.99: trend[:] = 0.0
    return trend - trend[ok].mean()


def single_raw(m, bb, rows, clip=True):
    c = np.asarray(MAPS[f'{m}|b{bb}']['coef']); v = XS[rows] @ c[:6] + c[6]
    return np.maximum(MAPS[f'{m}|b{bb}']['floor'], v) if clip else v


def build(j, bb):
    """Stained eval labels, reconstruction and null labels (+ sensitivities) for target j, draw bb."""
    n = names[j]; sel = Mk[:, j] & (b == bb); ev = np.flatnonzero(sel & (sp == 2))
    unst = np.flatnonzero(np.isin(sl, UNST[bb]))
    out = dict(target=n, draw=bb, ev=ev, unst=unst); post = []
    if j < 8:
        m = S8[j]; xo = sm[f'{m}_single_antibody_model_unmixed'].values
        t0 = np.arcsinh(xo[sel & CAL] / COF[m]); mu, sd = t0.mean(), t0.std() + 1e-6
        f = lambda x: (np.arcsinh(x / COF[m]) - mu) / sd
        xr_ev = single_raw(m, bb, ev); out['recon'] = f(xr_ev) - TREND_V10[ev, j]; out['raw_fid'] = corr(xr_ev, xo[ev])
        out['replay'] = f(xo[ev]) - TREND_V10[ev, j]
        out['deriv_ev'] = 1.0 / np.sqrt(COF[m]**2 + xo[ev]**2) / sd
        xn = single_raw(m, bb, unst); xn_unc = single_raw(m, bb, unst, clip=False); zn = f(xn)
        out['null_censored'] = float((xn <= MAPS[f'{m}|b{bb}']['floor'] * (1 + 1e-6)).mean())
    else:
        g = GRP[j]; xo = sm[f'{g}_full_model_unmixed'].values
        ref = (ab == 'unstained') & (b == bb) & CAL; med = np.median(xo[ref]); mad = np.median(np.abs(xo[ref] - med)) * 1.4826 + 1e-6
        selc = (ab == 'all') & (b == bb)
        t0 = np.arcsinh((xo[selc & CAL] - med) / mad); mu, sd = t0.mean(), t0.std() + 1e-6
        f = lambda x: (np.arcsinh((x - med) / mad) - mu) / sd
        slides = np.unique(sl[sel])
        if len(slides) >= 2:   # make_targets_v5 per-slide robust z, stats from clean split-0 Y_v4 of each slide
            parts, st = [], {}
            for s in slides:
                a = T['Y_v4'][sel & (sl == s) & CAL, j].astype(np.float64); q1, md, q3 = np.percentile(a, [25, 50, 75])
                st[s] = (md, max((q3 - q1) / 1.349, 1e-6)); parts.append((a - md) / st[s][1])
            rr = np.concatenate(parts); post = [(s, st[s][1], st[s][0], rr.mean(), rr.std()) for s in slides]
        y = f(xo[ev]) - TREND_V10[ev, j]; fac_ev = np.ones(len(ev))
        for s, scale, md, rm, rs in post:
            k = sl[ev] == s; y[k] = ((y[k] - md) / scale - rm) / rs; fac_ev[k] = 1.0 / (scale * rs)
        out['recon'] = y; out['replay'] = y; out['raw_fid'] = 1.0
        out['deriv_ev'] = fac_ev / np.sqrt(mad**2 + (xo[ev] - med)**2) / sd
        xn = xo[unst]; xn_unc = xn; zn = f(xn); out['null_censored'] = float('nan')
    out['Y_ev'] = Y[ev, j]
    trn = np.zeros(len(unst))   # null detrend: same xfit procedure, fitted per unstained slide
    for s in UNST[bb]:
        k = sl[unst] == s; trn[k] = xfit_trend(unst[k], zn[k])
    out['null_trend_var_share'] = float(np.var(trn) / np.var(zn)); zd = zn - trn
    if post:   # draw-1 grp: null scaled by each stained replicate's v5 factor; noise variance = eval-count-weighted mean
        w = np.array([(sl[ev] == p[0]).sum() for p in post], float); w /= w.sum()
        k2 = float(np.sum(w / np.array([p[1] * p[4] for p in post])**2))
    else:
        k2 = 1.0
    out['null_var'] = k2 * float(np.var(zd)); out['null_var_nodetrend'] = k2 * float(np.var(zn))
    out['null_var_split2'] = k2 * float(np.var(zd[sp[unst] == 2]))
    out['null_var_by_rep'] = {s: k2 * float(np.var(zd[sl[unst] == s])) for s in UNST[bb]}
    out['null_label'] = zd * np.sqrt(k2)
    out['delta_noise_var'] = float(np.mean(out['deriv_ev']**2) * np.var(xn_unc))   # (ii) asinh-propagated raw null variance
    _, inv = np.unique(T['fov'][unst], return_inverse=True); cnt = np.bincount(inv)
    out['null_fov_share'] = float(np.var((np.bincount(inv, weights=zd) / cnt)[inv]) / np.var(zd))
    return out


if __name__ == '__main__':
    goal = list(range(8)) + [9, 10, 11]
    with Pool(22) as pool: res = pool.starmap(build, [(j, bb) for j in goal for bb in (0, 1)])
    val, rel, nl = [], [], {}
    for o in res:
        d = 'b10' if o['draw'] == 0 else 'b01'
        val.append(dict(target=o['target'], draw=o['draw'], direction=d, n_eval=len(o['ev']), r_raw_vs_authors_unmixed=o['raw_fid'],
                        r_recon_vs_v10Y=corr(o['recon'], o['Y_ev']), max_abs_replay_err=float(np.max(np.abs(o['replay'] - o['Y_ev'])))))
        vy = float(np.var(o['Y_ev'])); R = lambda nv: 1 - nv / vy
        rr = dict(target=o['target'], draw=o['draw'], direction=d, n_eval=len(o['ev']), n_null=len(o['unst']), var_Y_eval=vy,
                  null_var=o['null_var'], reliability=R(o['null_var']), r_max=float(np.sqrt(max(R(o['null_var']), 0))),
                  r_max_null_nodetrend=float(np.sqrt(max(R(o['null_var_nodetrend']), 0))),
                  r_max_null_split2=float(np.sqrt(max(R(o['null_var_split2']), 0))),
                  r_max_delta_method=float(np.sqrt(max(R(o['delta_noise_var']), 0))),
                  null_trend_var_share=o['null_trend_var_share'], null_fov_share=o['null_fov_share'], null_censored=o['null_censored'])
        for s, v in o['null_var_by_rep'].items(): rr[f'r_max_{sn[s].split("/")[1]}_{sn[s].split("/")[-1]}'] = float(np.sqrt(max(R(v), 0)))
        rel.append(rr); nl[f'{o["target"]}|{o["draw"]}|G'] = o['unst']; nl[f'{o["target"]}|{o["draw"]}|null'] = o['null_label']
    V = pd.DataFrame(val); Rl = pd.DataFrame(rel)
    V.to_csv(HERE + '/BSCCM_validation_cc.csv', index=False); Rl.to_csv(HERE + '/BSCCM_reliability_cc.csv', index=False)
    os.makedirs(W + '/derived_ref', exist_ok=True); np.savez(W + '/derived_ref/n126_null_labels.npz', **nl)
    pd.set_option('display.width', 250); print(V.round(4).to_string()); print(Rl.round(4).to_string())
    print('implied max GOAL (mean r_max over 22):', round(Rl.r_max.mean(), 4))
