"""N131: shared LF-marker latent.
MarkerEncoder h: masked marker vector (12 BSCCM targets: 8 singles + 4 pooled groups, values + presence) -> z (latent_dim)
MarkerDecoder g: z -> 8 single markers, + the 4 pooled groups as a LINEAR read-out of g's 8 outputs
SharedHead     : image side for scripts/train_lf.py: pooled encoder features -> z_img (Linear) -> g -> all 13 targets in the
                 trainer's column order (autofl = a further linear read-out of g's 8 outputs). Every prediction passes through g.
All values in BSCCM label units (targets_v5cx_v10.npz); external datasets are mapped by a per-dataset affine in the AE script."""
import torch, torch.nn as nn

SINGLES = ['single:CD45', 'single:CD123', 'single:CD19', 'single:CD56', 'single:CD14', 'single:CD16', 'single:HLA-DR', 'single:CD3']
GROUPS = ['grp:CD123/HLA-DR/CD14', 'grp:CD3/CD19/CD56', 'grp:CD45', 'grp:CD16']
AE_INPUTS = SINGLES + GROUPS


def mlp(i, w, o):
    return nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, o))


class MarkerEncoder(nn.Module):
    def __init__(self, dim=32, width=256):
        super().__init__(); self.net = mlp(2 * len(AE_INPUTS), width, dim)

    def forward(self, v, m):   # v (B, 12) values (anything where m is False, NaN allowed), m (B, 12) presence
        m = m.bool(); v = torch.where(m, v, torch.zeros_like(v))
        return self.net(torch.cat([v, m.to(v.dtype)], 1))


class MarkerDecoder(nn.Module):
    def __init__(self, dim=32, width=256):
        super().__init__(); self.g = mlp(dim, width, len(SINGLES)); self.ro = nn.Linear(len(SINGLES), len(GROUPS))

    def forward(self, z):   # -> (B, 12) in AE_INPUTS order
        s = self.g(z); return torch.cat([s, self.ro(s)], 1)


def hide_mask(m, gen=None):
    """Masked-AE corruption: for each row with k >= 1 measured entries hide a uniform random number 1..k of them.
    Returns the VISIBLE mask (subset of m)."""
    m = m.bool(); k = m.sum(1)
    nh = (torch.rand(len(m), generator=gen, device=m.device) * k.float()).floor().long() + 1   # 1..k
    nh = torch.minimum(nh, k)
    sc = torch.rand(m.shape, generator=gen, device=m.device); sc = torch.where(m, sc, torch.full_like(sc, 2.))
    rank = sc.argsort(1).argsort(1)   # measured entries first, random order
    return m & (rank >= nh[:, None])


class SharedHead(nn.Module):
    """Replaces train_lf.py's model['reg']: forward(h) -> (B, K) predictions in the trainer's target order, all via g(zproj(h))."""

    def __init__(self, nf, dim, names, width=256):
        super().__init__()
        names = [str(n) for n in names]
        if sorted(names) != sorted(AE_INPUTS + ['autofl']): raise ValueError(f'SharedHead: target schema {names}')
        self.zproj = nn.Linear(nf, dim); self.dec = MarkerDecoder(dim, width); self.autofl = nn.Linear(len(SINGLES), 1)
        order = AE_INPUTS + ['autofl']
        self.register_buffer('perm', torch.tensor([order.index(n) for n in names]), persistent=False)

    def z(self, h): return self.zproj(h)

    def forward(self, h):
        out = self.dec(self.zproj(h))
        return torch.cat([out, self.autofl(out[:, :len(SINGLES)])], 1)[:, self.perm]
