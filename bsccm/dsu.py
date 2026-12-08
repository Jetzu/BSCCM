"""N115: DSU feature-statistic uncertainty (Li et al., ICLR 2022 'Uncertainty modeling for out-of-distribution generalization';
the non-adversarial form of ABRA, arXiv 2603.05622) as forward hooks on encoder stages, training only.

For a stage output x (B, C, H, W): mu, sig = per-sample channel mean / std over H, W; their batch standard deviations
s_mu, s_sig (over B) scale Gaussian draws: beta = mu + eps_mu * s_mu, gamma = sig + eps_sig * s_sig;
x' = gamma * (x - mu) / sig + beta. Each hooked stage call draws its own coin (probability p per stage per forward, as in DSU;
two stages at p = .5 -> at least one perturbation in 75 % of batches); identity in eval mode. Uses only the current source batch (no
target-draw data). The coin is a private CPU generator (train_lf reseeds it per epoch, resume-safe); the Gaussian draws use the device's
global RNG like dropout / drop-path."""
import torch
import torch.nn as nn


class DSUHook:
    def __init__(self, p, seed, eps=1e-6):
        if not 0 <= p <= 1: raise ValueError('DSU p must be in [0, 1]')
        self.p, self.eps = float(p), eps
        self.coin = torch.Generator().manual_seed(int(seed))   # private CPU stream: the global RNG (data order) is not consumed
        self.calls = 0; self.applied = 0

    def perturb(self, x):
        xf = x.float()
        mu = xf.mean((2, 3), keepdim=True); sig = (xf.var((2, 3), keepdim=True) + self.eps).sqrt()
        s_mu = (mu.var(0, keepdim=True) + self.eps).sqrt(); s_sig = (sig.var(0, keepdim=True) + self.eps).sqrt()
        beta = mu + torch.randn_like(mu) * s_mu; gamma = sig + torch.randn_like(sig) * s_sig
        return ((xf - mu) / sig * gamma + beta).to(x.dtype)

    def __call__(self, module, inputs, output):
        if not module.training or self.p == 0 or output.dim() != 4 or output.shape[0] < 2: return output
        self.calls += 1
        if torch.rand(1, generator=self.coin).item() >= self.p: return output
        self.applied += 1
        return self.perturb(output)


def attach_dsu(encoder, p, stages, seed):
    """Register one DSUHook per listed stage index of a timm ConvNeXt (encoder.stages); returns (hook, handles)."""
    from timm.models.convnext import ConvNeXt
    if not isinstance(encoder, ConvNeXt): raise ValueError('--dsu needs a timm ConvNeXt encoder (NCHW stage outputs)')
    idx = [int(s) for s in str(stages).split(',') if s != '']
    if not idx or any(i < 0 or i >= len(encoder.stages) for i in idx): raise ValueError(f'--dsu-stages {stages}: valid 0..{len(encoder.stages) - 1}')
    hook = DSUHook(p, seed); handles = [encoder.stages[i].register_forward_hook(hook) for i in idx]
    return hook, handles
