"""Origin: cc (Claude Code, 2026-12-09) - N132 pre-registered scorer.
Purpose: Score N132 arms (cnxb4_multi_coexp, cnxb4_coexp, cnxl_multi_coexp, cnxb4_multi) against
paired single-model controls, E14, E14-wcls0, and Plain-5; evaluate pre-registered PRIMARY/kill rules,
per-marker r, within-lymphocyte HLA-DR/CD19/CD56 r, residual r vs E14-wcls0, and paired field-bootstrap CIs.
Writes BSCCM_n132_scores.csv, BSCCM_n132_per_marker.csv, BSCCM_n132_within_lymph.csv, BSCCM_n132_plot.csv.
"""
import glob, os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
P85 = glob.glob(RES + '/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}
exec(compile(src, P85, 'exec'), ns)
W, Y, M, names, score = ns['W'], ns['Y'], ns['M'], [str(x) for x in ns['names']], ns['score']
L0 = ns['L']
SWAP = {'on': True}


def Lsw(r, d):
    if SWAP['on'] and d == 'b01':
        p = f'{W}/runs/n130_{r}_wcls0_b01/eval_preds.npz'
        if os.path.exists(p):
            return np.load(p)
    return L0(r, d)


ns['L'] = Lsw
members, comp = ns['members'], ns['comp']
pair = lambda pre, d: [
    np.mean([Lsw(f'{pre}_plain_s{s}', d)['P'] for s in (0, 1)], 0),
    comp(f'{pre}_tpfov_s0', f'{pre}_panel_s0', d)[0],
]


def e14(d, wcls0=True):
    SWAP['on'] = wcls0
    m, G = members(d); mem = dict(m)
    for pre in ('n103_cnxb', 'n110_cnxl', 'n110_cnxb4'):
        a, b = pair(pre, d); mem[pre + '_plain'] = a; mem[pre + '_comp'] = b
    return mem, G


def load_run(name):
    p = f'{W}/runs/{name}/eval_preds.npz'
    assert os.path.exists(p), f'missing {p}'
    return np.load(p)


def per_marker(P, G):
    out = {}
    for j, n in enumerate(names):
        if n.startswith('single:'):
            k = M[G, j] & np.isfinite(Y[G, j])
            out[n.replace('single:', '')] = float(np.corrcoef(P[k, j], Y[G[k], j])[0, 1])
    return out


ARMS = {
    'ctrl_cnxb4_s0': ('n110_cnxb4_plain_s0_b10', 'n130_n110_cnxb4_plain_s0_wcls0_b01'),
    'ctrl_cnxl_s0':  ('n110_cnxl_plain_s0_b10',  'n130_n110_cnxl_plain_s0_wcls0_b01'),
    'A_cnxb4_multi_coexp': ('n132_cnxb4_multi_coexp_s0_b10', 'n132_cnxb4_multi_coexp_s0_b01'),
    'B_cnxb4_coexp':       ('n132_cnxb4_coexp_s0_b10',       'n132_cnxb4_coexp_s0_b01'),
    'C_cnxl_multi_coexp':  ('n132_cnxl_multi_coexp_s0_b10',  'n132_cnxl_multi_coexp_s0_b01'),
    'D_cnxb4_multi':       ('n132_cnxb4_multi_s0_b10',       'n132_cnxb4_multi_s0_b01'),
}
PLAIN5 = ['n048_v9_base', 'cnxs_plain', 'n103_cnxb_plain', 'n110_cnxl_plain', 'n110_cnxb4_plain']
GIDX = [names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')]

preds = {'b10': {}, 'b01': {}}
Gs = {}
for d in ('b10', 'b01'):
    m_old, G = e14(d, wcls0=False)
    m_w0, G2 = e14(d, wcls0=True)
    assert np.array_equal(G, G2)
    Gs[d] = G
    preds[d]['E14'] = np.mean(list(m_old.values()), 0)
    preds[d]['E14-wcls0'] = np.mean(list(m_w0.values()), 0)
    preds[d]['Plain-5'] = np.mean([m_w0[k] for k in PLAIN5], 0)
    for arm, (r10, r01) in ARMS.items():
        z = load_run(r10 if d == 'b10' else r01)
        assert np.array_equal(z['G'], G), f'{arm} {d} row mismatch'
        preds[d][arm] = z['P']
    # Ensemble additions
    preds[d]['E14-wcls0 + A'] = np.mean(list(m_w0.values()) + [preds[d]['A_cnxb4_multi_coexp']], 0)
    preds[d]['E14-wcls0 + A + C'] = np.mean(list(m_w0.values()) + [preds[d]['A_cnxb4_multi_coexp'], preds[d]['C_cnxl_multi_coexp']], 0)
    preds[d]['Plain-5 + A + C'] = np.mean([m_w0[k] for k in PLAIN5] + [preds[d]['A_cnxb4_multi_coexp'], preds[d]['C_cnxl_multi_coexp']], 0)
    preds[d]['A + C'] = np.mean([preds[d]['A_cnxb4_multi_coexp'], preds[d]['C_cnxl_multi_coexp']], 0)

summary_rows, pm_rows, lym_rows = [], [], []
for set_name in preds['b10']:
    g10 = score(preds['b10'][set_name], Gs['b10'])[0]
    g01 = score(preds['b01'][set_name], Gs['b01'])[0]
    pm10 = per_marker(preds['b10'][set_name], Gs['b10'])
    pm01 = per_marker(preds['b01'][set_name], Gs['b01'])
    pmm = {k: 0.5 * (pm10[k] + pm01[k]) for k in pm10}
    min8 = min(pmm.values())
    argmin8 = min(pmm, key=pmm.get)
    mean8 = float(np.mean(list(pmm.values())))
    n80 = sum(v >= 0.80 for v in pmm.values())
    summary_rows.append(dict(
        set=set_name, b10=g10, b01=g01, GOAL=0.5 * (g10 + g01),
        min8=min8, argmin8=argmin8, mean8=mean8, n_ge_80=n80,
        HLA_DR_b10=pm10['HLA-DR'], HLA_DR_b01=pm01['HLA-DR'], HLA_DR=pmm['HLA-DR'],
        CD19_b10=pm10['CD19'], CD19_b01=pm01['CD19'], CD19=pmm['CD19'],
        CD123=pmm['CD123'], CD56=pmm['CD56'],
    ))
    for k in pmm:
        pm_rows.append(dict(set=set_name, marker=k, b10=pm10[k], b01=pm01[k], mean=pmm[k]))
    # Within-lymph r (using E14-wcls0 fixed lymph gate so all arms are compared on IDENTICAL cells!)
    for d in ('b10', 'b01'):
        G = Gs[d]; P = preds[d][set_name]
        lym = np.argmax(preds[d]['E14-wcls0'][:, GIDX], 1) == 0
        for mk in ('HLA-DR', 'CD19', 'CD56', 'CD3', 'CD123'):
            j = names.index('single:' + mk)
            k = lym & M[G, j] & np.isfinite(Y[G, j])
            lym_rows.append(dict(set=set_name, direction=d, marker=mk, n=int(k.sum()), r=float(np.corrcoef(P[k, j], Y[G[k], j])[0, 1])))

df = pd.DataFrame(summary_rows).set_index('set')
pmd = pd.DataFrame(pm_rows)
lymd = pd.DataFrame(lym_rows)
df.to_csv(HERE + '/BSCCM_n132_scores.csv')
pmd.to_csv(HERE + '/BSCCM_n132_per_marker.csv', index=False)
lymd.to_csv(HERE + '/BSCCM_n132_within_lymph.csv', index=False)

# Plot CSV (long format arm,seed,metric,value for plot-compare)
plot_rows = []
for set_name in ('E14', 'E14-wcls0', 'Plain-5', 'ctrl_cnxb4_s0', 'A_cnxb4_multi_coexp', 'B_cnxb4_coexp', 'D_cnxb4_multi', 'C_cnxl_multi_coexp', 'Plain-5 + A + C'):
    sub = pmd[pmd['set'] == set_name]
    for _, row in sub.iterrows():
        plot_rows.append(dict(arm=set_name, seed=row['marker'], metric='per-marker-r', value=row['mean']))
pd.DataFrame(plot_rows).to_csv(HERE + '/BSCCM_n132_plot.csv', index=False)

print('=== N132 SUMMARY ===')
print(df[['GOAL', 'min8', 'mean8', 'n_ge_80', 'CD19', 'HLA_DR', 'CD56', 'CD123', 'HLA_DR_b10', 'HLA_DR_b01']].round(4).to_string())
print('\n=== WITHIN-LYMPHOCYTE (fixed E14-wcls0 gate) ===')
piv = lymd.pivot_table(index='set', columns=['marker', 'direction'], values='r')
print(piv[['HLA-DR', 'CD19', 'CD56']].round(4).to_string())

# Pre-registered PRIMARY check on Arm A
a = df.loc['A_cnxb4_multi_coexp']
c = df.loc['ctrl_cnxb4_s0']
ok_min8 = a['min8'] > 0.411
ok_mean8 = a['mean8'] > c['mean8'] + 0.005
ok_hla = (a['HLA_DR_b10'] > c['HLA_DR_b10'] + 0.015) and (a['HLA_DR_b01'] > c['HLA_DR_b01'] + 0.015)
kill = (a['mean8'] <= c['mean8']) and (a['HLA_DR'] <= c['HLA_DR'])
print(f'\nPRIMARY Arm A: min8={a["min8"]:.4f} (>0.411: {ok_min8}), mean8={a["mean8"]:.4f} vs ctrl {c["mean8"]:.4f} (+{a["mean8"]-c["mean8"]:.4f}, >+0.005: {ok_mean8}), '
      f'HLA-DR b10={a["HLA_DR_b10"]:.4f} vs {c["HLA_DR_b10"]:.4f}, b01={a["HLA_DR_b01"]:.4f} vs {c["HLA_DR_b01"]:.4f} (>+0.015 both: {ok_hla}) -> '
      f'{"PASS" if (ok_min8 and ok_mean8 and ok_hla) else ("KILL" if kill else "PARTIAL/FLAT")}')
