"""N116 PRE-REGISTERED scorer (item Plan 2026-12-08 12:20:04 CET; written before any specialist finished).
Test gate (label-free): lineage = argmax of the E12 mean prediction's (grp:CD3/CD19/CD56, grp:CD16, single:CD14) heads -> lymph/gran/mono.
Cascade: p' = 0.5 p_E12 + 0.5 p_spec_c for a test cell gated c (all targets; weight fixed a priori).
PRIMARY: GOAL(cascade) > .7021. Kill: lymph specialist's within-lymph r <= E12's on BOTH HLA-DR and CD19 in BOTH directions.
Secondary: within-lineage r per target (specialist vs E12); lymph-only blend; blend-weight curve (post hoc, descriptive only); CIs vs E12.
Provenance: specialists complete; args == n110_cnxl_plain_s0_<d> except out, train_rows (== rows_<lin>_<d>.npy), epochs (== gate_counts),
zoom (2 for lymph, else unchanged); n_train == len(rows file); other new options at default."""
import glob, json, os, sys, numpy as np, pandas as pd
P85 = glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, score, M, Y, c11, names, W_ = (ns[k] for k in ('L', 'comp', 'members', 'score', 'M', 'Y', 'c11', 'names', 'W'))
sys.path.insert(0, glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/N097-*')[0]); import n097_lineage as Lm
HERE = os.path.dirname(os.path.abspath(__file__)); R = W_ + '/runs/'; EX = {'b10': 0, 'b01': 1}; NB = 2000; LIN = ('lymph', 'gran', 'mono')
GC = pd.read_csv(f'{HERE}/gate_counts.csv'); gidx = [list(names).index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]
fkey = lambda G: Lm.B.SLIDE[G].astype(np.int64) * 100000 + Lm.B.FOV[G].astype(np.int64)


def check(d, lin):
    run = f'n116_cnxl_spec_{lin}_{d}'; assert os.path.exists(R + run + '/result.json'), (run, 'incomplete')
    J = json.load(open(R + run + '/result.json')); a = J['args']; t = json.load(open(R + f'n110_cnxl_plain_s0_{d}/result.json'))['args']
    rf = f'{HERE}/rows_{lin}_{d}.npy'; assert os.path.samefile(a['train_rows'], rf), run
    assert int(J['n_train']) == len(np.load(rf)), (run, J['n_train'])
    assert int(a['epochs']) == int(GC[(GC.direction == d) & (GC.lineage == lin)].epochs.iloc[0]), run
    assert float(a['zoom']) == (2.0 if lin == 'lymph' else float(t['zoom'])), run
    diff = {k for k in set(a) | set(t) if a.get(k) != t.get(k)} - {'out', 'train_rows', 'epochs', 'zoom'}
    assert all(a.get(k) in (None, '', 0, 0.0, -1, '3') for k in diff if k not in t), (run, sorted(diff))
    assert not (diff & set(t)), (run, sorted(diff & set(t)))


def wr(P, G, w):
    o = []
    for j in c11:
        k = M[G, j]; ww = w[:, k]; x = P[k, j]; yy = Y[G[k], j]; s = ww.sum(1, keepdims=True)
        dx = x - (ww * x).sum(1, keepdims=True) / s; dy = yy - (ww * yy).sum(1, keepdims=True) / s
        o.append((ww * dx * dy).sum(1) / np.sqrt((ww * dx * dx).sum(1) * (ww * dy * dy).sum(1)))
    return np.mean(o, 0)


r_ = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 20 else np.nan
rows, boot, within, curve, gates = [], {}, [], [], []
for d in EX:
    m, G = members(d); base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f'n110_cnxl_plain_s{s}', d)['P'] for s in (0, 1)]; lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    E12 = np.mean(base + b + [np.mean(lp, 0), lc], 0)
    cls = np.argmax(E12[:, gidx], 1); S = np.empty_like(E12)
    for c, lin in enumerate(LIN):
        check(d, lin); sp = L(f'n116_cnxl_spec_{lin}', d); assert np.array_equal(sp['G'], G); S[cls == c] = sp['P'][cls == c]
        gates.append(dict(direction=d, lineage=lin, n_test=int((cls == c).sum()), frac=float((cls == c).mean())))
    lym = cls == 0
    sets = {'E12': E12, 'cascade 0.5/0.5 (PRIMARY)': .5 * E12 + .5 * S, 'lymph-only blend': np.where(lym[:, None], .5 * E12 + .5 * S, E12),
            'specialists alone': S}
    fk = fkey(G); uf, inv = np.unique(fk, return_inverse=True); rng = np.random.default_rng(EX[d])
    Wb = np.stack([np.bincount(rng.integers(0, len(uf), len(uf)), minlength=len(uf))[inv] for _ in range(NB)]).astype(np.float32)
    e12b = wr(E12, G, Wb)
    for k_, P in sets.items():
        rows.append(dict(set=k_, direction=d, GOAL=score(P, G)[0])); boot[k_] = boot.get(k_, 0) + (wr(P, G, Wb) - e12b) / 2
    for w in np.round(np.arange(0, 1.01, .1), 1): curve.append(dict(direction=d, w_spec=w, GOAL=score((1 - w) * E12 + w * S, G)[0]))
    for c, lin in enumerate(LIN):
        for j in c11:
            k = M[G, j] & (cls == c); y = Y[G[k], j]
            within.append(dict(direction=d, lineage=lin, target=names[j], n=int(k.sum()), r_E12=r_(E12[k, j], y), r_spec=r_(S[k, j], y), r_blend=r_(.5 * E12[k, j] + .5 * S[k, j], y)))
df = pd.DataFrame(rows); s = df.pivot_table(index='set', columns='direction', values='GOAL', sort=False); s['GOAL'] = s[['b10', 'b01']].mean(1)
assert np.isfinite(s.GOAL).all(); s['delta_vs_E12'] = s.GOAL - s.loc['E12', 'GOAL']
s['ci_lo_vs_E12'] = [np.quantile(boot[k], .025) for k in s.index]; s['ci_hi_vs_E12'] = [np.quantile(boot[k], .975) for k in s.index]
assert np.isfinite(s.values).all(), 'non-finite score or CI'   # gate AF3
wi = pd.DataFrame(within); cu = pd.DataFrame(curve).pivot_table(index='w_spec', columns='direction', values='GOAL'); cu['GOAL'] = cu.mean(1)
s.round(5).to_csv(f'{HERE}/n116_scores.csv'); wi.to_csv(f'{HERE}/n116_within_lineage.csv', index=False); cu.round(5).to_csv(f'{HERE}/n116_weight_curve.csv')
pd.DataFrame(gates).to_csv(f'{HERE}/n116_test_gate.csv', index=False)
print(s.round(5).to_string()); print(wi[wi.lineage == 'lymph'].round(3).to_string(index=False)); print(cu.round(5).to_string())
lw = wi[(wi.lineage == 'lymph') & wi.target.isin(['single:HLA-DR', 'single:CD19'])]
assert len(lw) == 4 and np.isfinite(lw[['r_spec', 'r_E12']].values).all(), lw   # gate AF3
kill = bool((lw.r_spec <= lw.r_E12).all()); p = s.loc['cascade 0.5/0.5 (PRIMARY)', 'GOAL']
v = 'IMPROVED' if p > .7021 else ('KILL' if kill else 'FLAT')
print(f'PRIMARY GOAL(cascade) = {p:.5f} (E12 {s.loc["E12", "GOAL"]:.5f}); lymph specialist <= E12 on HLA-DR & CD19 in both directions: {kill} -> {v}')
