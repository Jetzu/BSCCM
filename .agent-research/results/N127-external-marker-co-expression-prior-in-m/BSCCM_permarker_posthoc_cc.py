"""Origin: cc (Claude Code, 2026-12-09). Purpose: N127 POST HOC (descriptive, not the verdict): overall per-marker r (new GOAL metric) for E14,
the pre-registered E14+prior, and an HLA-DR-only prior variant at w .5 / 1.0. Writes n127_permarker_posthoc.csv."""
import glob, json, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
cf = json.load(open(HERE + '/prior_coef.json'))
P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]; src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, Y, M, names = ns['L'], ns['comp'], ns['members'], ns['Y'], ns['M'], [str(x) for x in ns['names']]
pair = lambda pre, d: [np.mean([L(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0]]
gidx = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]; rows = []
def blend(E, lym, tg, w):
    P = E.copy()
    for t in tg:
        mod = cf['models'][t]; j = names.index(t); mu, sd = E[lym, j].mean(), E[lym, j].std()
        F = np.stack([(E[lym, names.index(k)] - E[lym, names.index(k)].mean()) / E[lym, names.index(k)].std() for k in mod['features']], 1)
        P[lym, j] = E[lym, j] + w * (F @ np.asarray(mod['beta']) - (E[lym, j] - mu) / sd) * sd
    return P
for d in ('b10', 'b01'):
    m, G = members(d); E = np.mean(list(m.values()) + pair('n103_cnxb', d) + pair('n110_cnxl', d) + pair('n110_cnxb4', d), 0)
    lym = np.argmax(E[:, gidx], 1) == 0
    sets = {'E14': E, 'E14+prior w.5 (pre-reg)': blend(E, lym, ['single:HLA-DR', 'single:CD19'], .5),
            'HLA-DR-only prior w.5 (post hoc)': blend(E, lym, ['single:HLA-DR'], .5), 'HLA-DR-only prior w1 (post hoc)': blend(E, lym, ['single:HLA-DR'], 1.)}
    for k, P in sets.items():
        for j, n in enumerate(names):
            if not n.startswith('single'): continue
            kk = M[G, j] & np.isfinite(Y[G, j]); rows.append(dict(set=k, d=d, target=n, r=np.corrcoef(P[kk, j], Y[G[kk], j])[0, 1]))
df = pd.DataFrame(rows).groupby(['set', 'target']).r.mean().unstack(); df['min8'] = df.min(1); df['mean8'] = df.iloc[:, :8].mean(1)
df.to_csv(HERE + '/n127_permarker_posthoc.csv'); print(df.round(3).T.to_string())
