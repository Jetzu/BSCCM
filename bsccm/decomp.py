"""N128 stage 2: source-decomposed head for scripts/train_lf.py --ext-ifc --decomp-sources 1, plus the ConvNeXt S-BIAD452 stem.

Ported from the stage-1 module DecomposedHead (.agent-research/results/N128-source-decomposed-multi-source-training/
BSCCM_train_ifc_decomp_cc.py): shared head w0 + per-source delta head delta_s (zero init, L2-penalised by the caller) + per-source
FiLM on the pooled feature h_s = f * (1 + gamma_s) + beta_s (zero init). Here the sources fall into GROUPS that have different
output heads: 'bs' = BSCCM source-draw slides (w0 = model['reg'], K outputs), 'ifc' = S-BIAD452 samples (w0 = the N081 IFC head,
9 outputs). A cell of an UNSEEN source of a group (local id -1) is predicted with w0 on f * (1 + mean gamma) + mean beta, the mean
taken over that group's sources only, and no delta head (BSCCM test-draw cells: mean over the BSCCM slides).
Every option in train_lf.py that uses this module defaults to off."""
import torch, torch.nn as nn


class SourceDecomposed(nn.Module):
    """FiLM + delta heads over grouped sources. groups = {name: (n_sources, n_out)} in a fixed order."""
    def __init__(self, nf, groups):
        super().__init__()
        if not groups or any(int(s) < 1 or int(o) < 1 for s, o in groups.values()):
            raise ValueError('SourceDecomposed needs >= 1 source and >= 1 output per group')
        self.groups = {k: (int(s), int(o)) for k, (s, o) in groups.items()}
        off, self.offset = 0, {}
        for k, (s, _) in self.groups.items(): self.offset[k] = off; off += s
        self.n_sources = off
        self.delta = nn.ModuleDict({k: nn.ModuleList(nn.Linear(nf, o) for _ in range(s)) for k, (s, o) in self.groups.items()})
        for d in self.delta.values():
            for lin in d: nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self.gamma = nn.Parameter(torch.zeros(off, nf))
        self.beta = nn.Parameter(torch.zeros(off, nf))

    def _src(self, f, src, group):
        if src is None: return torch.full((len(f),), -1, dtype=torch.long, device=f.device)
        src = torch.as_tensor(src, device=f.device).long()
        if src.shape != (len(f),) or (src >= self.groups[group][0]).any() or (src < -1).any():
            raise ValueError(f'source ids for group {group!r} must be -1 (unseen) or in [0, {self.groups[group][0]})')
        return src

    def film(self, f, src, group):
        """f * (1 + gamma_s) + beta_s; unseen (-1) -> mean gamma / beta over the group's sources."""
        src = self._src(f, src, group); o, n = self.offset[group], self.groups[group][0]
        gam, bet = self.gamma[o:o + n], self.beta[o:o + n]
        seen = (src >= 0)[:, None].to(gam.dtype); idx = src.clamp_min(0)
        g = seen * gam[idx] + (1 - seen) * gam.mean(0, keepdim=True)
        b = seen * bet[idx] + (1 - seen) * bet.mean(0, keepdim=True)
        return f.float() * (1 + g) + b

    def delta_out(self, h, src, group):
        """Additive per-source head output on the FiLM'd feature h; zero (and no graph into any delta) for unseen cells."""
        src = self._src(h, src, group); out = h.new_zeros(len(h), self.groups[group][1])
        for s, lin in enumerate(self.delta[group]):
            k = src == s
            if k.any(): out[k] = lin(h[k]).to(out.dtype)
        return out

    def l2(self):
        """Sum of squares of all delta weights and biases (every group)."""
        return sum(lin.weight.float().square().sum() + lin.bias.float().square().sum() for d in self.delta.values() for lin in d)


def bsccm_heads(model, h, src):
    """train_lf fwd() with --decomp-sources: regression = w0 (model['reg']) on the FiLM'd feature + delta; class heads see raw h."""
    hf = model['decomp'].film(h, src, 'bs')
    return model['reg'](hf) + model['decomp'].delta_out(hf, src, 'bs'), model['c3'](h), model['c10'](h), h


def convnext_ifc_stem(net):
    """S-BIAD452 BF1/BF2/SSC stem for a timm ConvNeXt: same geometry as net.stem[0] with 3 input channels (bias kept)."""
    c = net.stem[0]
    return nn.Conv2d(3, c.out_channels, kernel_size=c.kernel_size, stride=c.stride, padding=c.padding, bias=c.bias is not None)


@torch.no_grad()
def init_convnext_ifc_stem(stem, net, bf_rows):
    """As N081 for ResNet-50: mean LED-Brightfield DATA filters copied to BF1/BF2/SSC without rescaling (no presence/phase/DF/DPC
    filters); the conv bias is copied (ConvNeXt's patchify conv has one, ResNet conv1 has none)."""
    w = net.stem[0].weight
    stem.weight.copy_(w[:, bf_rows].mean(1, keepdim=True).expand(-1, 3, -1, -1))
    if stem.bias is not None: stem.bias.copy_(net.stem[0].bias)


def convnext_ifc_features(enc, stem, x):
    """Pooled feature of an IFC image: own patchify conv -> the SHARED stem LayerNorm, stages, norm_pre and head (pool + norm)."""
    h = enc.stem[1](stem(x.contiguous(memory_format=torch.channels_last)))
    return enc.forward_head(enc.norm_pre(enc.stages(h)))
