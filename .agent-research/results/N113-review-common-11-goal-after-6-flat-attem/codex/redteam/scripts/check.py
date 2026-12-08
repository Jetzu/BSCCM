from pathlib import Path
src = Path('../../n113_diag.py').read_text()
src = src[:src.index('rows, boot =')]
exec(compile(src, 'n113_diag.py', 'exec'))
base_load = L
loads = {}
def checked(r, d):
    z = base_load(r, d)
    loads[r] = z['G']
    return z
ns['L'] = L = checked
diffs = {}
absolute = {}
for d in EX:
    loads.clear()
    m, G = members(d)
    base = list(m.values())
    b = [np.mean([L(f'n103_cnxb_plain_s{s}', d)['P'] for s in (0, 1)], 0),
         comp('n103_cnxb_tpfov_s0', 'n103_cnxb_panel_s0', d)[0]]
    lp = [L(f"{'n110' if s < 2 else ('n111' if s < 4 else 'n112')}_cnxl_plain_s{s}", d)['P'] for s in range(8)]
    lc = comp('n110_cnxl_tpfov_s0', 'n110_cnxl_panel_s0', d)[0]
    assert all(np.array_equal(g, G) for g in loads.values())
    assert len(set(G)) == len(G)
    assert np.all(ns['T']['batch'][G] == EX[d])
    assert np.all(ns['T']['split'][G] == 2)
    s = Lm.B.SLIDE[G]
    pairs = np.column_stack([s, Lm.B.FOV[G]])
    k, inv = np.unique(pairs, axis=0, return_inverse=True)
    assert len(k) == len(np.unique(s.astype('int64') * 100000 + pairs[:,1]))
    pred = {label: np.mean(p, axis=0) for label,p in {
        'E8': base, 'E12': base+b+[lc,np.mean(lp[:2],0)],
        'all19': base+b+[lc]+lp, 'all8one': base+b+[lc,np.mean(lp,0)],
        'fresh15': base+b+[lc]+lp[4:]}.items()}
    print(d, 'aligned files/cells/fields/slides:', len(loads), len(G), len(k),len(np.unique(s)))
    print('point scores', {label: score(p,G)[0] for label,p in pred.items()})
    rng = np.random.default_rng(EX[d] + 100)
    w = np.zeros((NB, len(k)), dtype=np.int16)
    for sl in np.unique(s):
        idx = np.flatnonzero(k[:,0] == sl)
        w[:,idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=NB)
    def fast(P):
        out = []
        for j in c11:
            use = M[G,j]
            x = P[use,j].astype(float)
            y = Y[G[use],j].astype(float)
            x -= x.mean()
            y -= y.mean()
            totals = np.array([np.bincount(inv[use], v,minlength=len(k)) for v in (np.ones_like(x), x, y, x*x, y*y,x*y)]).T
            n, sx, sy, sx2, sy2, sxy = (w @ totals).T
            out.append((sxy - sx*sy/n)/np.sqrt((sx2-sx*sx/n)*(sy2-sy*sy/n)))
        return np.mean(out, axis=0)
    vals = {label:fast(p) for label,p in pred.items()}
    for label, other in [('all19','E8'), ('all19','E12'), ('fresh15','E12'), ('all8one','E12')]:
        key = label+'-'+other
        diffs[key] = diffs.get(key, 0) + (vals[label] - vals[other]) / 2
    for label, v in vals.items():
        absolute[label] = absolute.get(label, 0) + v/2
for label, v in (diffs | absolute).items():
    assert np.isfinite(v).all()
    print(label, 'stratified mean, limits, tail:', v.mean(), np.quantile(v,[.025,.975]), np.mean(v<=0))
