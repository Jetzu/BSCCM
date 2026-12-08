"""N113: pairwise residual correlation (prediction - label, per GOAL target, then mean over targets) among the all-19 members."""
import glob, itertools, numpy as np
P85 = glob.glob('/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-*/n085_score.py')[0]
src = open(P85).read(); src = src[:src.index('SETS = {')]; ns = {}; exec(compile(src, P85, 'exec'), ns)
L, comp, members, M, Y, c11 = ns['L'], ns['comp'], ns['members'], ns['M'], ns['Y'], ns['c11']
for d in ('b10', 'b01'):
    m, G = members(d); mem = list(m.values())
    mem += [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0), comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0], comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]]
    mem += [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    rs = []
    for a, b in itertools.combinations(range(len(mem)), 2):
        rs.append(np.mean([np.corrcoef(mem[a][M[G, j], j] - Y[G[M[G, j]], j], mem[b][M[G, j], j] - Y[G[M[G, j]], j])[0, 1] for j in c11]))
    rs = np.array(rs); print(d, len(mem), 'members; pairwise residual r: median %.3f, 5-95%% [%.3f, %.3f], min %.3f' % (np.median(rs), *np.quantile(rs, [.05, .95]), rs.min()))
