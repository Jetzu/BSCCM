"""Origin: cc (Claude Code, 2026-12-09) - extends N127 BSCCM_prior_cc.py with acyclic targets.
Purpose: Fit frozen within-lymphocyte linear co-expression priors ONLY on external Cleanet HD PBMC.fcs
(zero BSCCM data read):
  - single:HLA-DR ~ (CD19, CD3, CD56, CD45, CD14, CD123)
  - single:CD19   ~ (CD3, CD56, CD45, CD14, CD123)        [NO HLA-DR input]
  - single:CD56   ~ (CD3, CD19, CD45, CD14, CD123)        [NO HLA-DR input]
Writes BSCCM_coexp_prior.json in the N132 results folder.
"""
import hashlib, json, os
import numpy as np
import flowio

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
FCS = W + '/external/cleanet/HD PBMC.fcs'
COF, ALPHA = 150.0, 1.0
SPEC = {
    'single:HLA-DR': ['single:CD19', 'single:CD3', 'single:CD56', 'single:CD45', 'single:CD14', 'single:CD123'],
    'single:CD19':   ['single:CD3', 'single:CD56', 'single:CD45', 'single:CD14', 'single:CD123'],
    'single:CD56':   ['single:CD3', 'single:CD19', 'single:CD45', 'single:CD14', 'single:CD123'],
}


def valley(x):
    lo, hi = np.percentile(x, [0.5, 99.5])
    h, e = np.histogram(x, bins=np.arange(lo, hi + 0.25, 0.25))
    c = 0.5 * (e[1:] + e[:-1])
    k = np.convolve(h, np.ones(3) / 3.0, 'same')
    i0 = int(np.argmax(k))
    right = np.flatnonzero((c >= c[i0] + 1.5) & (k >= 0.05 * k[i0]))
    left = np.flatnonzero(c <= c[i0] - 1.5)
    far = right if len(right) else left
    if len(far) == 0:
        return None
    i1 = int(far[np.argmax(k[far])])
    a, b = sorted((i0, i1))
    return float(c[a + int(np.argmin(k[a:b + 1]))])


def main():
    f = flowio.FlowData(FCS); t = f.text; n = int(t['par'])
    lab = [t.get(f'p{i}s') or t.get(f'p{i}n') for i in range(1, n + 1)]
    X = np.reshape(np.asarray(f.events, dtype=np.float32), (-1, n))
    col = {l[:-2]: i for i, l in enumerate(lab) if l and l.endswith('-A')}
    ms = ['CD45', 'CD3', 'CD19', 'CD56', 'CD14', 'CD123', 'HLA-DR']
    A = {m: np.arcsinh(X[:, col[m]] / COF) for m in ms + ['Viability']}
    th = {m: valley(A[m]) for m in ('Viability', 'CD45', 'CD3', 'CD19', 'CD56')}
    live = A['Viability'] < th['Viability'] if th['Viability'] is not None else np.ones(len(X), bool)
    leuk = live & (A['CD45'] > th['CD45'])
    th['CD14'] = valley(A['CD14'][leuk])
    mono = leuk & (A['CD14'] > th['CD14'])
    lym = leuk & ~mono & ((A['CD3'] > th['CD3']) | (A['CD19'] > th['CD19']) | (A['CD56'] > th['CD56']))
    Z = {'single:' + m: (A[m][lym] - A[m][lym].mean()) / A[m][lym].std() for m in ms}
    out = dict(
        source='Cleanet Zenodo 15726118 HD PBMC.fcs',
        n_events=int(len(X)), n_live=int(live.sum()), n_leuk=int(leuk.sum()), n_lymph=int(lym.sum()),
        thresholds=th, cofactor=COF, alpha=ALPHA, models={},
    )
    for tgt, feats in SPEC.items():
        Fmat = np.stack([Z[k] for k in feats], 1)
        y = Z[tgt]
        beta = np.linalg.solve(Fmat.T @ Fmat + ALPHA * np.eye(Fmat.shape[1]), Fmat.T @ y)
        r = float(np.corrcoef(Fmat @ beta, y)[0, 1])
        out['models'][tgt] = dict(features=feats, beta=beta.tolist(), r_in_sample=r, r2_in_sample=float(r * r))
    out_p = os.path.join(HERE, 'BSCCM_coexp_prior.json')
    with open(out_p, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
