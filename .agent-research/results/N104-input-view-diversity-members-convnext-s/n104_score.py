"""N104 pre-registered score (written before any N104 result was read). PRIMARY: GOAL(E8 + V_bf + V_df, 10 equal members) > .7021,
kill <= .6967. Co-primary: E8 + V_bf + V_dfn (same bar) AND mean per-target residual correlation r(V_bf, V_dfn) below the E8
member-pair mean (.902 b10 / .939 b01). Secondary: each view alone, E8 + each view, residual correlation of each view with E8.
Writes n104_scores.csv, n104_residual_corr.csv."""
import os, numpy as np, pandas as pd
src = open('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py').read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, '/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py', 'exec'), ns)
L, score, members, Y, M, names, c11 = ns['L'], ns['score'], ns['members'], ns['Y'], ns['M'], ns['names'], ns['c11']
HERE = os.path.dirname(os.path.abspath(__file__))
def rescorr(P, Q, G):   # mean over common-11 targets of the correlation of signed residuals (prediction - label)
    out = []
    for j in c11:
        k = M[G, j]; y = Y[G[k], j]; out.append(np.corrcoef(P[k, j] - y, Q[k, j] - y)[0, 1])
    return float(np.mean(out))
views = {}
for v in ('vbf', 'vdf', 'vdfn'):
    if all(os.path.exists(f'/hnvme/workspace/v181bb10-bsccm/runs/n104_{v}_{d}/eval_preds.npz') for d in ('b10', 'b01')): views[v] = v
sets = {'E8': [], 'E8 + V_bf + V_df (PRIMARY)': ['vbf', 'vdf'], 'E8 + V_bf + V_dfn (co-primary)': ['vbf', 'vdfn'],
        'E8 + V_bf': ['vbf'], 'E8 + V_df': ['vdf'], 'E8 + V_dfn': ['vdfn'], 'V_bf alone': 'vbf', 'V_df alone': 'vdf', 'V_dfn alone': 'vdfn'}
rows, rc = [], []
for name, use in sets.items():
    need = [use] if isinstance(use, str) else use
    if any(u not in views for u in need): continue
    g, mm = [], []
    for d in ('b10', 'b01'):
        m, G = members(d); vp = {}
        for u in need:
            z = L(f'n104_{u}', d); assert np.array_equal(z['G'], G); vp[u] = z['P']
        P = vp[use] if isinstance(use, str) else np.mean(list(m.values()) + [vp[u] for u in use], 0)
        a, b = score(P, G); g.append(a); mm.append(b)
    rows.append(dict(set=name, b10=g[0], b01=g[1], GOAL=np.mean(g), MM3=np.mean(mm)))
for d in ('b10', 'b01'):
    m, G = members(d); E8 = np.mean(list(m.values()), 0)
    vp = {u: L(f'n104_{u}', d)['P'] for u in views}
    for u in vp: rc.append(dict(direction=d, pair=f'{u} vs E8', r=rescorr(vp[u], E8, G)))
    if 'vbf' in vp and 'vdfn' in vp: rc.append(dict(direction=d, pair='vbf vs vdfn', r=rescorr(vp['vbf'], vp['vdfn'], G)))
    if 'vbf' in vp and 'vdf' in vp: rc.append(dict(direction=d, pair='vbf vs vdf', r=rescorr(vp['vbf'], vp['vdf'], G)))
df = pd.DataFrame(rows); df.to_csv(HERE + '/n104_scores.csv', index=False); print(df.to_string(index=False))
r = pd.DataFrame(rc); r.to_csv(HERE + '/n104_residual_corr.csv', index=False); print(r.to_string(index=False))
