"""Origin: cc (Claude Code, 2026-12-09) - no upstream.
Purpose: N127 (pre-registered in the item Plan) external marker co-expression prior learned on Cleanet HD PBMC (unmixed FCS values),
applied in marker space to the E14 lymphocyte heads (HLA-DR, CD19).
  stage fit   : Cleanet -> gates (written rule) -> within-lymph z-scored asinh(x/150) -> ridge coefficients -> prior_coef.json (frozen)
  stage apply : E14 (n110_score.py composition) -> predicted lymph gate -> blend w=.5 -> GOAL, within-lymph r, CIs; writes n127_*.csv
usage: python3 -I BSCCM_prior_cc.py fit|apply
"""
import glob, json, os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
W = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
FCS = W + '/external/cleanet/HD PBMC.fcs'
TARGETS = {'single:HLA-DR': 'HLA-DR', 'single:CD19': 'CD19'}
PREDS = {'single:HLA-DR': 'HLA-DR', 'single:CD19': 'CD19', 'single:CD3': 'CD3', 'single:CD56': 'CD56', 'single:CD45': 'CD45',
         'single:CD14': 'CD14', 'single:CD123': 'CD123'}          # BSCCM head -> Cleanet marker (CD16 absent in Cleanet)
COF, ALPHA, WBLEND = 150.0, 1.0, 0.5


def valley(x):
    """Gate threshold (DEVIATION 2026-12-09, decided on Cleanet only, before any BSCCM score; see item Changes): density minimum between the
    main (global) mode and the highest mode >= 1.5 asinh units ABOVE it with >= 5 % of its density; if none, the highest mode >= 1.5 below; histogram bin .25 on [p0.5, p99.5], 3-bin smoothing."""
    lo, hi = np.percentile(x, [.5, 99.5]); h, e = np.histogram(x, bins=np.arange(lo, hi + .25, .25)); c = .5 * (e[1:] + e[:-1])
    k = np.convolve(h, np.ones(3) / 3, 'same'); i0 = int(np.argmax(k))
    right = np.flatnonzero((c >= c[i0] + 1.5) & (k >= .05 * k[i0])); left = np.flatnonzero(c <= c[i0] - 1.5)
    far = right if len(right) else left       # positive population above the main mode; else the main mode IS the positives
    if len(far) == 0: return None
    i1 = int(far[np.argmax(k[far])]); a, b = sorted((i0, i1))
    return float(c[a + int(np.argmin(k[a:b + 1]))])


def fit():
    import flowio
    f = flowio.FlowData(FCS); t = f.text; n = int(t['par'])
    lab = [t.get(f'p{i}s') or t.get(f'p{i}n') for i in range(1, n + 1)]
    X = np.reshape(np.asarray(f.events, dtype=np.float32), (-1, n))
    col = {l[:-2]: i for i, l in enumerate(lab) if l and l.endswith('-A')}
    A = {m: np.arcsinh(X[:, col[m]] / COF) for m in ['CD45', 'CD3', 'CD19', 'CD56', 'CD14', 'CD123', 'HLA-DR', 'Viability']}
    th = {m: valley(A[m]) for m in ('Viability', 'CD45', 'CD3', 'CD19', 'CD56')}
    live = A['Viability'] < th['Viability'] if th['Viability'] is not None else np.ones(len(X), bool)
    leuk = live & (A['CD45'] > th['CD45'])
    th['CD14'] = valley(A['CD14'][leuk]); mono = leuk & (A['CD14'] > th['CD14'])
    lym = leuk & ~mono & ((A['CD3'] > th['CD3']) | (A['CD19'] > th['CD19']) | (A['CD56'] > th['CD56']))
    out_frac = {k: float(v[lym].mean()) for k, v in (('T', A['CD3'] > th['CD3']), ('B', A['CD19'] > th['CD19']),
                                                     ('NK', (A['CD56'] > th['CD56']) & (A['CD3'] <= th['CD3'])))}
    Z = {m: (A[m][lym] - A[m][lym].mean()) / A[m][lym].std() for m in PREDS.values()}
    out = dict(source='Cleanet Zenodo 15726118 HD PBMC.fcs', n_events=int(len(X)), n_live=int(live.sum()), n_leuk=int(leuk.sum()),
               n_lymph=int(lym.sum()), n_mono=int(mono.sum()), lymph_composition=out_frac, thresholds=th, cofactor=COF, alpha=ALPHA, models={})
    for tgt, m in TARGETS.items():
        feats = [k for k, v in PREDS.items() if v != m]; F = np.stack([Z[PREDS[k]] for k in feats], 1); y = Z[m]
        beta = np.linalg.solve(F.T @ F + ALPHA * np.eye(F.shape[1]), F.T @ y)
        r2 = 1 - ((y - F @ beta) ** 2).mean() / y.var()
        out['models'][tgt] = dict(features=feats, beta=beta.tolist(), r2_in_sample=float(r2),
                                  r_with_each={k: float(np.corrcoef(Z[PREDS[k]], y)[0, 1]) for k in feats})
    json.dump(out, open(HERE + '/prior_coef.json', 'w'), indent=1); print(json.dumps(out, indent=1))


def apply():
    cf = json.load(open(HERE + '/prior_coef.json'))
    P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]; src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}
    exec(compile(src, P85, 'exec'), ns)
    L, comp, members, score, Y, names = ns['L'], ns['comp'], ns['members'], ns['score'], ns['Y'], [str(x) for x in ns['names']]
    def pair(pre, d):
        return [np.mean([L(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0]]
    gidx = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]
    rows, within = [], []
    for d in ('b10', 'b01'):
        m, G = members(d); E14 = np.mean(list(m.values()) + pair('n103_cnxb', d) + pair('n110_cnxl', d) + pair('n110_cnxb4', d), 0)
        lym = np.argmax(E14[:, gidx], 1) == 0
        sets = {'E14': E14}
        for w in (WBLEND, .25, 1.0):
            Pn = E14.copy()
            for tgt, mod in cf['models'].items():
                j = names.index(tgt); mu, sd = E14[lym, j].mean(), E14[lym, j].std()
                F = np.stack([(E14[lym, names.index(k)] - E14[lym, names.index(k)].mean()) / E14[lym, names.index(k)].std()
                              for k in mod['features']], 1)
                prior = F @ np.asarray(mod['beta']); zt = (E14[lym, j] - mu) / sd
                Pn[lym, j] = E14[lym, j] + w * (prior - zt) * sd
            sets[f'E14 + prior w{w}' + (' (PRIMARY)' if w == WBLEND else '')] = Pn
        for k, P in sets.items():
            g, mm = score(P, G); rows.append(dict(set=k, direction=d, GOAL=g))
            for tgt in ('single:HLA-DR', 'single:CD19'):
                j = names.index(tgt); kk = lym & np.isfinite(Y[G, j]) & ns['M'][G, j]
                within.append(dict(set=k, direction=d, target=tgt, n=int(kk.sum()), r=float(np.corrcoef(P[kk, j], Y[G[kk], j])[0, 1])))
    df = pd.DataFrame(rows).pivot_table(index='set', columns='direction', values='GOAL', sort=False); df['GOAL'] = df[['b10', 'b01']].mean(1)
    wi = pd.DataFrame(within); df.to_csv(HERE + '/n127_scores.csv'); wi.to_csv(HERE + '/n127_within_lymph.csv', index=False)
    print(df.round(5).to_string()); print(wi.round(3).to_string(index=False))
    p = df.loc[f'E14 + prior w{WBLEND} (PRIMARY)', 'GOAL']; e = df.loc['E14', 'GOAL']
    h = wi[wi.target == 'single:HLA-DR'].pivot(index='set', columns='direction', values='r')
    mech = bool((h.loc[f'E14 + prior w{WBLEND} (PRIMARY)'] > h.loc['E14']).all())
    v = 'IMPROVED' if p > .7087 and mech else ('KILL' if p <= e or not mech else 'FLAT')
    print(f'PRIMARY GOAL(E14 + prior w{WBLEND}) = {p:.5f} vs bar .7087 (E14 {e:.5f}); within-lymph HLA-DR up in both directions: {mech} -> {v}')


if __name__ == '__main__':
    {'fit': fit, 'apply': apply}[sys.argv[1]]()
