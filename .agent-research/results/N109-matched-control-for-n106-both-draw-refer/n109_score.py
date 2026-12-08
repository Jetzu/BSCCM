"""N109 PRE-REGISTERED readout (item Plan, 2026-12-04): on the b01 GOAL cells, delta_M = mean over seeds of GOAL(matched both-draw
model M, n109_matched_fov_s0/s1) - mean GOAL(inductive n051_v10_base b01, seeds 0/1). >= +.02 -> draw-1 labels carry most of the
gap; <= +.005 -> N106 gain mostly volume/exposure. Also: N106 reference (unmatched) and E8 for context; paired FOV bootstrap SD of
delta_M (1000 resamples of test fields). Writes n109_scores.csv, n109_boot.csv."""
import os, numpy as np, pandas as pd
P85 = '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py'
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
W, T, M, Y, c11, members = ns['W'], ns['T'], ns['M'], ns['Y'], ns['c11'], ns['members']
HERE = os.path.dirname(os.path.abspath(__file__)); R = W + '/runs/'
m, G = members('b01'); E8 = np.mean(list(m.values()), 0)


def on_goal(run):
    z = np.load(R + run + '/eval_preds.npz'); pos = {g: i for i, g in enumerate(z['G'])}
    ix = np.array([pos.get(g, -1) for g in G]); assert (ix >= 0).all(), (run, int((ix < 0).sum()))
    return z['P'][ix]


def per_target(P, rows=None):
    out = []
    for j in c11:
        k = M[G, j] if rows is None else (M[G, j] & rows)
        out.append(np.corrcoef(P[k, j], Y[G[k], j])[0, 1])
    return np.array(out)


arms = {'inductive n051 s0': ['n051_v10_base_b01'], 'inductive n051 s1': ['n051_v10_base_s1_b01'],
        'matched M s0': ['n109_matched_fov_s0'], 'matched M s1': ['n109_matched_fov_s1'],
        'N106 reference s0': ['n106_ref_fov_s0'], 'N106 reference s1': ['n106_ref_fov_s1']}
P = {k: on_goal(v[0]) for k, v in arms.items()}; P['E8'] = E8
rows = [dict(arm=k, GOAL_b01=float(per_target(v).mean())) for k, v in P.items()]
df = pd.DataFrame(rows)
g = dict(zip(df.arm, df.GOAL_b01))
ind = np.mean([g['inductive n051 s0'], g['inductive n051 s1']]); mat = np.mean([g['matched M s0'], g['matched M s1']])
ref = np.mean([g['N106 reference s0'], g['N106 reference s1']])
summ = pd.DataFrame([dict(arm='inductive (2-seed mean)', GOAL_b01=ind), dict(arm='matched M (2-seed mean)', GOAL_b01=mat),
                     dict(arm='N106 reference (2-seed mean)', GOAL_b01=ref)])
df = pd.concat([df, summ]); df.to_csv(HERE + '/n109_scores.csv', index=False); print(df.round(4).to_string(index=False))
dM, dR = mat - ind, ref - ind
# paired FOV bootstrap over test fields
fk = None
for a, b in (('slide', 'fov'), ('SLIDE', 'FOV')):
    if a in T.files and b in T.files: fk = T[a][G].astype(np.int64) * 100000 + T[b][G].astype(np.int64)
if fk is None:
    import glob, sys
    sys.path.insert(0, glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N097-*')[0]); import n097_lineage as Lm
    fk = Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64)
uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(0); bs = []
for _ in range(1000):
    w = np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv]
    def sc(Q):
        out = []
        for j in c11:
            k = M[G, j]; ww = w[k]; x = Q[k, j]; y = Y[G[k], j]; s = ww.sum(); mx = (ww * x).sum() / s; my = (ww * y).sum() / s
            out.append((ww * (x - mx) * (y - my)).sum() / np.sqrt((ww * (x - mx) ** 2).sum() * (ww * (y - my) ** 2).sum()))
        return np.mean(out)
    s = {k: sc(P[k]) for k in ('inductive n051 s0', 'inductive n051 s1', 'matched M s0', 'matched M s1', 'N106 reference s0', 'N106 reference s1')}
    bs.append(dict(dM=(s['matched M s0'] + s['matched M s1'] - s['inductive n051 s0'] - s['inductive n051 s1']) / 2,
                   dR=(s['N106 reference s0'] + s['N106 reference s1'] - s['inductive n051 s0'] - s['inductive n051 s1']) / 2))
b = pd.DataFrame(bs); b.to_csv(HERE + '/n109_boot.csv', index=False)
print(f'delta_M (matched - inductive) = {dM:+.4f}  boot SD {b.dM.std():.4f}  95% [{b.dM.quantile(.025):+.4f}, {b.dM.quantile(.975):+.4f}]')
print(f'delta_R (N106 ref - inductive) = {dR:+.4f}  boot SD {b.dR.std():.4f}')
print(f'ratio delta_M / delta_R (descriptive only; M changes images, label counts and field coverage together, so this is NOT a label share): {dM / dR:.2f}')
# pre-registered category only; its causal readings (labels vs volume/exposure) are WITHDRAWN: M changes images, field coverage and
# per-marker label counts together (gate 6547a227 XF2, c413e77a XF1)
print('pre-registered category:', '>= +.02' if dM >= .02 else ('<= +.005' if dM <= .005 else 'between +.005 and +.02'), '(no causal reading)')
