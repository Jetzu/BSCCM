"""Origin: cc (Claude Code, 2026-12-09) - N132 helpers for scripts/train_lf.py.
Purpose: (1) Cleanet A8 3-channel LF + 7-marker external dataset loader (CleanetData / CleanetSet),
and (2) training-time acyclic within-lymphocyte external co-expression Pearson loss (coexp_loss)
using frozen linear weights fitted strictly on external Cleanet HD PBMC.
Every option in train_lf.py that uses this module defaults to off.
"""
import hashlib, json, os
import numpy as np
import torch

CLEANET_MARKERS = ['CD45', 'CD123', 'CD19', 'CD56', 'CD14', 'HLA-DR', 'CD3']


class CleanetData:
    """Packed Cleanet A8 label-free images (LightLoss, FSC, SSC; frames 0-2 only) + 7 BSCCM markers."""
    def __init__(self, root, donors, test_donors=''):
        self.path = os.path.realpath(os.path.join(root, 'lf.npy'))
        label_path = os.path.join(root, 'labels.npz')
        with np.load(label_path, allow_pickle=False) as z:
            self.names = [str(n) for n in z['names']]
            if self.names != CLEANET_MARKERS:
                raise ValueError(f'Cleanet marker schema mismatch: {self.names} != {CLEANET_MARKERS}')
            self.sample = z['sample'].astype(str)
            y = z['Y'].astype(np.float32)
            self.scale = z['chan_scale'].astype(np.float32)
            self.i_raw = z['I_raw'].astype(np.float32) if 'I_raw' in z else y.copy()
            self.mask = np.isfinite(y)
            if 'mask' in z:
                self.mask &= z['mask'].astype(bool)
        if y.shape != (len(self.sample), len(CLEANET_MARKERS)):
            raise ValueError('Cleanet Y/sample shape mismatch')
        if self.scale.shape != (3,) or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError('Cleanet chan_scale must contain 3 positive finite values')
        self.y = np.where(self.mask, y, 0.0).astype(np.float32)
        known = set(self.sample.tolist())
        requested = sorted({d.strip() for d in donors.split(',') if d.strip()})
        if not requested or (set(requested) - known):
            raise ValueError(f'Cleanet unknown/empty donors {requested}; known={sorted(known)}')
        test_req = sorted({d.strip() for d in str(test_donors).split(',') if d.strip()})
        if set(test_req) - known:
            raise ValueError(f'Cleanet unknown test donors {test_req}; known={sorted(known)}')
        if not set(requested).isdisjoint(test_req):
            raise ValueError(f'Cleanet train/test donor overlap: {sorted(set(requested) & set(test_req))}')
        self.train_donors = requested
        self.test_donors = test_req
        self.tr = np.flatnonzero(np.isin(self.sample, requested))
        self.ev = np.flatnonzero(np.isin(self.sample, test_req)) if test_req else np.array([], dtype=np.int64)
        if not len(self.tr) or not self.mask[self.tr].any():
            raise ValueError('Cleanet training rows empty')
        if test_req and (not len(self.ev) or not self.mask[self.ev].any()):
            raise ValueError('Cleanet evaluation rows empty')
        if np.intersect1d(self.tr, self.ev).size:
            raise AssertionError('Cleanet train/eval row leakage')
        x = np.load(self.path, mmap_mode='r', allow_pickle=False)
        if x.shape != (len(y), 3, 128, 128) or x.dtype.kind != 'f':
            raise ValueError('Cleanet lf.npy shape/dtype mismatch')
        st = os.stat(self.path)
        with open(label_path, 'rb') as fh:
            lbytes = fh.read()
        self.identity = dict(
            version=1, names=self.names, train_donors=self.train_donors, n_train=len(self.tr),
            chan_scale=self.scale.tolist(),
            labels_sha256=hashlib.sha256(lbytes).hexdigest(),
            train_rows_sha256=hashlib.sha256(self.tr.astype('<i8').tobytes()).hexdigest(),
            lf=dict(path=self.path, size=st.st_size, mtime_ns=st.st_mtime_ns, shape=list(x.shape), dtype=str(x.dtype)),
        )
        if self.test_donors:
            self.identity['test_donors'] = self.test_donors
            self.identity['n_eval'] = len(self.ev)
            self.identity['eval_rows_sha256'] = hashlib.sha256(self.ev.astype('<i8').tobytes()).hexdigest()


class CleanetSet(torch.utils.data.Dataset):
    def __init__(self, pack, train=True):
        self.pack = pack
        self.train = bool(train)
        self.rows = pack.tr if self.train else pack.ev
        self.x = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        g = int(self.rows[i])
        if self.train and self.pack.test_donors and self.pack.sample[g] in self.pack.test_donors:
            raise AssertionError('Cleanet test donor requested during training')
        if self.x is None:
            self.x = np.load(self.pack.path, mmap_mode='r', allow_pickle=False)
        x = np.array(self.x[g], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f'Cleanet non-finite input row {g}')
        return torch.from_numpy(x), torch.from_numpy(self.pack.y[g]), torch.from_numpy(self.pack.mask[g]), g

    def __getstate__(self):
        return {**self.__dict__, 'x': None}


def load_coexp_prior(path, names, device):
    """Load frozen Cleanet within-lymphocyte linear prior JSON and bind column indices."""
    with open(path, 'rb') as fh:
        raw = fh.read()
    spec = json.loads(raw.decode('utf-8'))
    sha = hashlib.sha256(raw).hexdigest()
    gate_cols = torch.tensor([names.index(n) for n in ('grp:CD3/CD19/CD56', 'grp:CD16', 'single:CD14')],
                             dtype=torch.long, device=device)
    models = []
    for tgt, mod in spec['models'].items():
        j = names.index(tgt)
        fcols = torch.tensor([names.index(k) for k in mod['features']], dtype=torch.long, device=device)
        beta = torch.tensor(mod['beta'], dtype=torch.float32, device=device)
        models.append((tgt, j, fcols, beta))
    if not models:
        raise ValueError('coexp prior JSON has no models')
    return dict(gate_cols=gate_cols, models=models, sha256=sha, targets=[m[0] for m in models])


def coexp_loss(p, y, m, prior, min_n=16):
    """Scale/offset-invariant batch Pearson loss on UNMEASURED lymphocyte slots (m[:, j] == 0).
    Conditioning uses REAL measured BSCCM labels where m == 1 and detached predictions where m == 0.
    Gradients flow ONLY into the unmeasured target predictions p[lym_unmeas, j].
    """
    p_f = p.float()
    p_det = p_f.detach()
    y_f = y.float()
    m_b = m > 0
    # Detached lymphocyte gate from strong lineage heads (never backpropagates into gate)
    lym = p_det.index_select(1, prior['gate_cols']).argmax(dim=1) == 0
    if int(lym.sum()) < min_n:
        return p_f.sum() * 0.0, 0
    # Hybrid conditioning vector inside predicted lymphocytes (strictly detached)
    u = torch.where(m_b[lym], y_f[lym], p_det[lym])
    losses = []
    for _tgt, j, fcols, beta in prior['models']:
        unmeas = ~m_b[lym, j]
        if int(unmeas.sum()) < min_n:
            continue
        with torch.no_grad():
            F_lym = u.index_select(1, fcols)
            sd = F_lym.std(dim=0, unbiased=False)
            F_z = torch.where(sd > 1e-4, (F_lym - F_lym.mean(dim=0)) / sd.clamp(min=1e-4), torch.zeros_like(F_lym))
            target = (F_z @ beta)[unmeas]
            tc = target - target.mean()
            t_ss = tc.square().sum()
            if t_ss < 1e-6:
                continue
        pred = p_f[lym, j][unmeas]
        pc = pred - pred.mean()
        r = (pc * tc).sum() / torch.sqrt(pc.square().sum() * t_ss + 1e-6)
        losses.append(1.0 - r)
    if not losses:
        return p_f.sum() * 0.0, 0
    return torch.stack(losses).mean(), len(losses)
