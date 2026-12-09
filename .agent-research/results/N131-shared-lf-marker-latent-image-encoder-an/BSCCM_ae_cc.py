"""Origin: cc (Claude Code, 2026-12-09) - Cleanet loader + gate rule from N127 BSCCM_prior_cc.py; S-BIAD452 labels from the N128 pack (read-only).
Purpose: N131 (pre-registered) masked marker autoencoder h/g (bsccm/shared_latent.py) on jointly measured cells:
  Cleanet HD PBMC + HD BM 1 (7 markers, no CD16; live CD45+ by the N127 valley rule per file; asinh(x/150), z-scored on the training files),
  S-BIAD452 (CD14, CD19, CD3, CD45, CD56; image-derived labels of the pack, per-run z-scored; all 5 donor-samples),
  BSCCM SOURCE-draw labels only (targets_v5cx_v10.npz; single slides 1 marker, 'all' slide pooled groups; same rows train_lf.py trains on).
  HELD OUT: Cleanet HD BM 2 (never used for statistics or training) -> per-marker leave-one-marker-out reconstruction r.
  Per-dataset per-marker affine (learned log-scale + offset; BSCCM = identity): external value v = s * u + o, u in BSCCM units.
  Corruption: hide a uniform 1..k of the k measured entries; loss = MSE on ALL measured entries in the dataset's own units, mean over
  (dataset, column) pairs present in the batch. Equal batch share per dataset.
usage: python3 -I BSCCM_ae_cc.py b10|b01   -> $BSCCM_WORK/runs/n131_ae_<dir>/ae.pt + n131_ae_eval_<dir>.csv (here)"""
import os, sys, json, time, hashlib, numpy as np, pandas as pd, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '../../..')); sys.path.insert(0, REPO)
from bsccm.shared_latent import MarkerEncoder, MarkerDecoder, hide_mask, AE_INPUTS, SINGLES
W = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
DIM, WIDTH, STEPS, BS, LR, SEED, COF = 32, 256, 15000, 512, 1e-3, 0, 150.0
CLEANET = {'single:CD45': 'CD45', 'single:CD123': 'CD123', 'single:CD19': 'CD19', 'single:CD56': 'CD56', 'single:CD14': 'CD14',
           'single:HLA-DR': 'HLA-DR', 'single:CD3': 'CD3'}
SBIAD = {'single:CD14': 'CD14', 'single:CD19': 'CD19', 'single:CD3': 'CD3', 'single:CD45': 'CD45', 'single:CD56': 'CD56'}
import glob, importlib.util as _iu
_sp = _iu.spec_from_file_location('n127_prior', glob.glob(os.path.dirname(HERE) + '/N127-*/BSCCM_prior_cc.py')[0]); _n127 = _iu.module_from_spec(_sp)
_sp.loader.exec_module(_n127); valley = _n127.valley   # N127 gate rule, unchanged


def cleanet(fn):
    import flowio
    f = flowio.FlowData(f'{W}/external/cleanet/{fn}.fcs'); t = f.text; n = int(t['par'])
    lab = [t.get(f'p{i}s') or t.get(f'p{i}n') for i in range(1, n + 1)]
    X = np.reshape(np.asarray(f.events, dtype=np.float32), (-1, n)); col = {l[:-2]: i for i, l in enumerate(lab) if l and l.endswith('-A')}
    A = {m: np.arcsinh(X[:, col[m]] / COF) for m in list(CLEANET.values()) + ['Viability']}
    th = {m: valley(A[m]) for m in ('Viability', 'CD45')}
    live = A['Viability'] < th['Viability'] if th['Viability'] is not None else np.ones(len(X), bool)
    keep = live & (A['CD45'] > th['CD45'])
    V = np.full((int(keep.sum()), 12), np.nan, np.float32)
    for k, m in CLEANET.items(): V[:, AE_INPUTS.index(k)] = A[m][keep]
    return V, dict(file=fn, n_events=len(X), n_live=int(live.sum()), n_kept=int(keep.sum()), thresholds=th)


def main(direction):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED); torch.set_num_threads(16)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    draw = 1 if direction == 'b10' else 0
    out = f'{W}/runs/n131_ae_{direction}'; os.makedirs(out, exist_ok=True)
    # --- BSCCM source draw (exactly train_lf.py's training rows for this protocol; only rows with >= 1 AE input) ---
    T = np.load(f'{W}/targets_v5cx_v10.npz'); names = [str(n) for n in T['names']]; cols = [names.index(n) for n in AE_INPUTS]
    has = (T['mask'].any(1) | (T['cls3'] >= 0)) & (T['hist_row'] < 0)
    tr = np.flatnonzero((T['batch'] == draw) & has)
    Mb = T['mask'][tr][:, cols] & np.isfinite(T['Y'][tr][:, cols]); keep = Mb.any(1)
    Vb = np.where(Mb, T['Y'][tr][:, cols], np.nan)[keep].astype(np.float32)
    assert (T['batch'][tr[keep]] == draw).all()
    # --- Cleanet (PBMC + BM 1 train; BM 2 held out) ---
    ctr = [cleanet(f) for f in ('HD PBMC', 'HD BM 1')]; cte, cte_info = cleanet('HD BM 2')
    Vc = np.concatenate([v for v, _ in ctr]); mu, sd = np.nanmean(Vc, 0), np.nanstd(Vc, 0)
    zc = lambda V: (V - mu) / np.where(np.isfinite(sd) & (sd > 0), sd, 1)
    Vc, Vc_te = zc(Vc).astype(np.float32), zc(cte).astype(np.float32)
    # --- S-BIAD452 (pack labels, read-only) ---
    z = np.load(f'{W}/external/sbiad452_pack/labels.npz', allow_pickle=False); sn = [str(n) for n in z['names']]
    Vs = np.full((len(z['Y']), 12), np.nan, np.float32)
    for k, m in SBIAD.items(): Vs[:, AE_INPUTS.index(k)] = z['Y'][:, sn.index(m)]
    with open(f'{W}/external/sbiad452_pack/labels.npz', 'rb') as f: sb_sha = hashlib.sha256(f.read()).hexdigest()
    data = [Vb, Vc, Vs]; dnames = ['bsccm', 'cleanet', 'sbiad452']
    # --- affine init: external z-units <- BSCCM units (moment match on BSCCM source-draw labels) ---
    mb, sb = np.nanmean(Vb, 0), np.nanstd(Vb, 0); sb = np.where(np.isfinite(sb) & (sb > 0), sb, 1.); mb = np.nan_to_num(mb)
    log_s = nn.Parameter(torch.tensor(np.tile(-np.log(sb), (2, 1)), dtype=torch.float32, device=dev))
    off = nn.Parameter(torch.tensor(np.tile(-mb / sb, (2, 1)), dtype=torch.float32, device=dev))
    enc, dec = MarkerEncoder(DIM, WIDTH).to(dev), MarkerDecoder(DIM, WIDTH).to(dev)
    opt = torch.optim.AdamW([{'params': list(enc.parameters()) + list(dec.parameters()), 'weight_decay': 1e-4},
                             {'params': [log_s, off], 'weight_decay': 0.}], lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05)
    D = [torch.tensor(v, device=dev) for v in data]; gen = torch.Generator(device=dev).manual_seed(SEED)

    def affine(d):   # (s, o) per column for dataset d; identity for BSCCM
        if d == 0: return torch.ones(12, device=dev), torch.zeros(12, device=dev)
        return log_s[d - 1].exp(), off[d - 1]

    def recon(V, vis, d):   # V dataset units (NaN = unmeasured), vis visible mask -> reconstruction in dataset units
        s, o = affine(d); u = (torch.nan_to_num(V) - o) / s
        return dec(enc(u, vis)) * s + o

    t0 = time.time(); hist = []
    for step in range(STEPS):
        loss_terms = []
        for d, V in enumerate(D):
            x = V[torch.randint(0, len(V), (BS,), device=dev, generator=gen)]; m = torch.isfinite(x)
            p = recon(x, hide_mask(m, gen), d); e = (p - torch.nan_to_num(x)) ** 2 * m
            per = e.sum(0) / m.sum(0).clamp(min=1); loss_terms.append(per[m.any(0)])
        loss = torch.cat(loss_terms).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0 or step == STEPS - 1:
            hist.append(dict(step=step, loss=float(loss))); print(f'{direction} step {step} loss {float(loss):.4f} {time.time() - t0:.0f}s', flush=True)
    enc.eval(); dec.eval()

    @torch.no_grad()
    def loo(V, d, dset, split, nmax=200000):   # per column: hide it, keep the other measured columns visible
        V = V[rng.permutation(len(V))[:nmax]]; X = torch.tensor(V, device=dev); m = torch.isfinite(X); rows = []
        for j in range(12):
            sel = m[:, j] & (m.sum(1) >= 2)
            if sel.sum() < 100: continue
            vis = m[sel].clone(); vis[:, j] = False
            p = torch.cat([recon(X[sel][i:i + 65536], vis[i:i + 65536], d)[:, j] for i in range(0, int(sel.sum()), 65536)]).cpu().numpy()
            y = V[sel.cpu().numpy(), j]; rows.append(dict(dataset=dset, split=split, marker=AE_INPUTS[j], n=int(sel.sum()), r=float(np.corrcoef(p, y)[0, 1])))
        return rows
    ev = loo(Vc_te, 1, 'cleanet HD BM 2', 'held-out') + loo(Vc, 1, 'cleanet HD PBMC + HD BM 1', 'in-sample') + \
        loo(Vs, 2, 'sbiad452 (all 5 samples)', 'in-sample') + loo(Vb, 0, f'bsccm draw {draw} (source)', 'in-sample')
    df = pd.DataFrame(ev); df.insert(0, 'direction', direction); df.to_csv(f'{HERE}/n131_ae_eval_{direction}.csv', index=False)
    print(df.round(3).to_string(index=False))
    with torch.no_grad():   # latent scale of BSCCM source cells (alignment target magnitude)
        Xb = torch.tensor(Vb[:20000], device=dev); zb = enc(torch.nan_to_num(Xb), torch.isfinite(Xb)); zsd = float(zb.std(0).mean())
    meta = dict(direction=direction, n=dict(zip(dnames, map(len, data))), n_cleanet_heldout=len(Vc_te), cleanet_train=[i for _, i in ctr],
                cleanet_heldout=cte_info, cleanet_mu=mu.tolist(), cleanet_sd=sd.tolist(), sbiad452_labels_sha256=sb_sha, steps=STEPS, bs_per_dataset=BS,
                lr=LR, seed=SEED, hist=hist, latent_sd_bsccm=zsd, affine_scale=log_s.exp().tolist(), affine_offset=off.tolist(), secs=time.time() - t0)
    torch.save(dict(enc={k: v.cpu() for k, v in enc.state_dict().items()}, dec={k: v.cpu() for k, v in dec.state_dict().items()},
                    latent_dim=DIM, width=WIDTH, bsccm_draw=draw, ae_inputs=AE_INPUTS, meta=meta), out + '/ae.pt')
    json.dump(meta, open(out + '/ae_meta.json', 'w'), indent=1, default=float); print('wrote', out + '/ae.pt', 'latent sd', round(zsd, 3))


if __name__ == '__main__':
    main(sys.argv[1])
