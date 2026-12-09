"""Origin: cc (Claude Code, 2026-12-09) - N129 multi-corpus SSL helpers.
Purpose: Load external 3-channel label-free WBC packs (S-BIAD452, Cleanet A8, S-BIAD505),
generate GPU-batched D4 + scale + shift + blur + gain/noise views, and pass through per-corpus
ConvNeXt patchify stems into the shared ConvNeXt trunk + SIGReg projector.
"""
import json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bsccm.decomp import convnext_ifc_stem, convnext_ifc_features


def _load_chan_scale(root):
    for fn in ('labels.npz', 'meta.npz'):
        p = os.path.join(root, fn)
        if os.path.isfile(p):
            with np.load(p, allow_pickle=False) as z:
                if 'chan_scale' in z:
                    sc = z['chan_scale'].astype(np.float32)
                    if sc.shape == (3,) and np.isfinite(sc).all() and (sc > 0).all():
                        return sc
    pj = os.path.join(root, 'pack.json')
    if os.path.isfile(pj):
        sc = np.asarray(json.load(open(pj))['chan_scale'], dtype=np.float32)
        if sc.shape == (3,) and np.isfinite(sc).all() and (sc > 0).all():
            return sc
    raise ValueError(f'cannot find valid 3-channel chan_scale in {root}')


class ExtLFDataset(torch.utils.data.Dataset):
    """Read-only mmap dataset of (3, 128, 128) pure label-free crops from one external pack."""
    def __init__(self, root):
        self.root = os.path.realpath(root)
        self.path = os.path.join(self.root, 'lf.npy')
        self.scale = _load_chan_scale(self.root)
        arr = np.load(self.path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 4 or arr.shape[1:] != (3, 128, 128) or arr.dtype.kind != 'f':
            raise ValueError(f'{self.path}: expected (N, 3, 128, 128) float array, got {arr.shape} {arr.dtype}')
        self.n = int(arr.shape[0])
        self.x = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode='r', allow_pickle=False)
        x = np.array(self.x[int(i)], dtype=np.float32)
        return torch.from_numpy(x)

    def __getstate__(self):
        return {**self.__dict__, 'x': None}


def make_ext_views_batch(x, scale, n_views, gen):
    """GPU-batched views for 3-channel non-directional LF crops: D4 + scale 0.9-1.1 + shift +-6 + blur + gain/noise."""
    x = x / scale[None, :, None, None]
    B, C, H, Wd = x.shape
    dev = x.device
    views = []
    for _ in range(n_views):
        # Random D4 symmetry per cell
        codes = torch.randint(0, 8, (B,), generator=gen, device=dev)
        y = torch.empty_like(x)
        for code in range(8):
            sel = codes == code
            if sel.any():
                part = torch.rot90(x[sel], code % 4, (-2, -1))
                y[sel] = part.flip(-1) if code >= 4 else part
        # Isotropic scale + shift
        sc = 0.9 + 0.2 * torch.rand(B, generator=gen, device=dev)
        d = 12 * torch.rand(B, 2, generator=gen, device=dev) - 6
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0] = 1.0 / sc
        theta[:, 1, 1] = 1.0 / sc
        theta[:, 0, 2] = -2.0 * d[:, 0] / (Wd * sc)
        theta[:, 1, 2] = -2.0 * d[:, 1] / (H * sc)
        y = F.grid_sample(y, F.affine_grid(theta, (B, C, H, Wd), align_corners=False),
                          padding_mode='reflection', align_corners=False)
        # Separable Gaussian blur sigma U(0, 0.8)
        sig = (0.8 * torch.rand(B, generator=gen, device=dev)).clamp(min=1e-3)
        t = torch.arange(-3, 4, device=dev, dtype=y.dtype)
        k = torch.exp(-0.5 * (t[None] / sig[:, None]) ** 2)
        k = k / k.sum(1, keepdim=True)
        kk = k[:, None, :].expand(B, C, 7).reshape(B * C, 1, 1, 7)
        y = F.conv2d(F.pad(y.reshape(1, B * C, H, Wd), (3, 3, 0, 0), mode='reflect'), kk, groups=B * C)
        y = F.conv2d(F.pad(y, (0, 0, 3, 3), mode='reflect'), kk.transpose(2, 3), groups=B * C).reshape(B, C, H, Wd)
        # Per-channel gain jitter + additive noise
        y = y * torch.exp(0.05 * torch.randn(B, C, 1, 1, generator=gen, device=dev))
        y = y + 0.05 * torch.randn(y.shape, generator=gen, device=dev)
        views.append(y)
    return views


def build_ext_stems(model, n_corpora):
    """Per-corpus 3-channel ConvNeXt patchify stems sharing model.stem[1] + stages + head."""
    if not hasattr(model, 'stem') or not hasattr(model, 'stages'):
        raise ValueError('--ext-ssl requires a timm ConvNeXt architecture')
    return nn.ModuleList([convnext_ifc_stem(model) for _ in range(n_corpora)])


def forward_ext(model, stem, x):
    return convnext_ifc_features(model, stem, x)
