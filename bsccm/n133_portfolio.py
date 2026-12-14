"""Origin: cc (Claude Code, 2026-12-09) - N134 & N136 training modules (N133 review portfolio).
Purpose:
  - N134: within_fov_gar_loss (O(N) within-FOV demeaned MSE + cosine direction loss) and ModelEMA.
  - N136: slide_coral_loss (same-draw multi-slide latent moment alignment), fft_style_mix
    (cross-slide low-frequency 2D-FFT amplitude mixing, phase/high-freq untouched), and
    HorvitzThompsonTailSampler (unbiased 4x upper-tail oversampling with exact 1/4 weights).
All functions are strictly source-draw-only during training and inert when disabled.
"""
from contextlib import contextmanager
import numpy as np
import torch


def within_fov_gar_loss(p, y, mask, fov, target_weight, min_n=4, cos_w=0.5, return_per_target=False):
    """O(B*K) within-FOV centered MSE + cos_w * within-FOV cosine direction loss (GAR, ICML 2025).

    Analytically invariant to arbitrary per-FOV additive label offsets b_{f,k}.
    Only (FOV, target) groups with >= min_n measured cells in the batch contribute.
    Setting cos_w=0.0 gives pure within-FOV centered MSE without empty-FOV cosine noise amplification.
    """
    m = mask.to(dtype=p.dtype)
    if (fov < 0).any():
        raise ValueError("within_fov_gar_loss received a non-training row (fov < 0)")
    u_f, inv = torch.unique(fov, return_inverse=True)
    nf = len(u_f)
    k_dim = p.shape[1]
    cnt = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, m)
    sum_p = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, p * m)
    sum_y = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, y * m)
    mean_p = sum_p / cnt.clamp_min(1.0)
    mean_y = sum_y / cnt.clamp_min(1.0)

    pc = (p - mean_p[inv]) * m
    yc = (y - mean_y[inv]) * m

    ok_fk = cnt >= min_n  # (F, K)
    ok_f = ok_fk.to(dtype=p.dtype)
    n_ok_k = ok_f.sum(0)  # (K,)

    # Within-FOV centered MSE (equals 0.5 * mean_{i,j in f} ((p_i - p_j) - (y_i - y_j))^2)
    sq_f = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, (pc - yc).square() * m)
    sq_f = sq_f / cnt.clamp_min(1.0)
    mse_k = (sq_f * ok_f).sum(0) / n_ok_k.clamp_min(1.0)

    per_k = mse_k
    if cos_w > 0.0:
        # Within-FOV scale-invariant cosine direction loss (1 - cos(pc, yc))
        dot_f = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, pc * yc * m)
        np2_f = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, pc.square() * m)
        ny2_f = torch.zeros((nf, k_dim), device=p.device, dtype=p.dtype).index_add_(0, inv, yc.square() * m)
        ok_cos = (ok_fk & (ny2_f > 1e-6)).to(dtype=p.dtype)
        cos_f = dot_f / torch.sqrt(np2_f * ny2_f + 1e-6)
        cos_k = ((1.0 - cos_f) * ok_cos).sum(0) / ok_cos.sum(0).clamp_min(1.0)
        has_cos = (ok_cos.sum(0) > 0).to(dtype=p.dtype)
        per_k = per_k + float(cos_w) * cos_k * has_cos
    if return_per_target:
        return per_k, (n_ok_k > 0)
    active = (n_ok_k > 0).to(dtype=p.dtype) * target_weight.to(dtype=p.dtype)
    denom = active.sum()
    if float(denom.detach()) <= 0.0:
        return p.sum() * 0.0
    return (per_k * active).sum() / denom.clamp_min(1e-6)


class ModelEMA:
    """Exponential moving average of model weights with warmup decay."""

    def __init__(self, model, decay=0.995):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in msd.items():
            sv = self.shadow[k]
            if sv.is_floating_point():
                sv.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                sv.copy_(v.detach())

    @contextmanager
    def apply_to(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=True)

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        for k, v in state["shadow"].items():
            self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def slide_coral_loss(h, slide_idx, sample_weight=None, min_n=8):
    """Multi-slide latent moment alignment across same-blood-tube source slides.

    Penalizes per-slide mean and per-channel SD deviation from the pooled batch distribution.
    Zero extra parameters (cannot absorb biological marker signal).
    When sample_weight is provided (e.g. Horvitz-Thompson weights), moments are unbiased for
    the true uniform blood-tube aliquot distribution.
    """
    if (slide_idx < 0).any():
        raise ValueError("slide_coral_loss received a non-training row (slide < 0)")
    h = h.float()
    if sample_weight is None:
        w = torch.ones(len(h), device=h.device, dtype=h.dtype)
    else:
        w = sample_weight.to(device=h.device, dtype=h.dtype).clamp_min(1e-8)

    w_all = w.sum().clamp_min(1e-6)
    mu_all = (h * w[:, None]).sum(0) / w_all
    var_all = ((h - mu_all).square() * w[:, None]).sum(0) / w_all
    sd_all = torch.sqrt(var_all + 1e-4)

    losses = []
    for s in torch.unique(slide_idx):
        sel = slide_idx == s
        if int(sel.sum()) < min_n:
            continue
        hs = h[sel]
        ws = w[sel]
        w_s = ws.sum().clamp_min(1e-6)
        mu_s = (hs * ws[:, None]).sum(0) / w_s
        var_s = ((hs - mu_s).square() * ws[:, None]).sum(0) / w_s
        sd_s = torch.sqrt(var_s + 1e-4)
        losses.append((mu_s - mu_all).square().mean() + (sd_s - sd_all).square().mean())

    if len(losses) < 2:
        return h.sum() * 0.0
    return torch.stack(losses).mean()


def fft_style_mix(x, slide_idx, p=0.5, rad=12, gen=None):
    """Cross-slide low-frequency 2D-FFT amplitude mixing (phase and r > rad untouched).

    Only mixes each cell with a partner from a DIFFERENT slide of the same training draw.
    """
    if p <= 0.0 or len(x) < 2:
        return x
    B, C, H, W_ = x.shape
    dev = x.device
    # Draw random partners from different slides (3 vectorized permutation rounds -> >99.9% valid)
    if gen is not None:
        partner = torch.randperm(B, generator=gen).to(dev)
        for _ in range(2):
            same = slide_idx[partner] == slide_idx
            if not same.any():
                break
            cand = torch.randperm(B, generator=gen).to(dev)
            partner = torch.where(same, cand, partner)
        coin = torch.rand(B, generator=gen).to(dev)
        alpha = 0.5 * torch.rand(B, generator=gen).to(dev)
    else:
        partner = torch.randperm(B, device=dev)
        for _ in range(2):
            same = slide_idx[partner] == slide_idx
            if not same.any():
                break
            cand = torch.randperm(B, device=dev)
            partner = torch.where(same, cand, partner)
        coin = torch.rand(B, device=dev)
        alpha = 0.5 * torch.rand(B, device=dev)

    valid = (coin < p) & (slide_idx[partner] != slide_idx)
    if not valid.any():
        return x
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha)).view(B, 1, 1, 1)

    X = torch.fft.rfft2(x.float(), norm="ortho")
    fy = torch.fft.fftfreq(H, d=1.0 / H, device=dev)
    fx = torch.fft.rfftfreq(W_, d=1.0 / W_, device=dev)
    low = (fy[:, None].square() + fx[None, :].square()) <= float(rad * rad)
    low = low.view(1, 1, H, W_ // 2 + 1)

    amp = X.abs()
    amp_partner = amp[partner]
    amp_mix = (1.0 - alpha) * amp + alpha * amp_partner
    # Exact phase preservation; exact identity for r > rad and where alpha == 0
    scale = torch.where(low & (amp > 1e-6), amp_mix / amp.clamp_min(1e-6), torch.ones_like(amp))
    x_out = torch.fft.irfft2(X * scale, s=(H, W_), norm="ortho")
    return x_out.to(x.dtype)


def compute_ht_tail_mask(Y, Mk, tr, names, q=0.98):
    """Identify upper-tail (y > q) single-marker cells STRICTLY within training rows tr."""
    is_tail = np.zeros(len(tr), dtype=bool)
    thresholds = {}
    for j, name in enumerate(names):
        if not str(name).startswith("single:"):
            continue
        m_j = Mk[tr, j] & np.isfinite(Y[tr, j])
        if not m_j.any():
            continue
        thr = float(np.quantile(Y[tr[m_j], j], q))
        hit = m_j & (Y[tr, j] > thr)
        is_tail |= hit
        thresholds[str(name)] = dict(q=float(q), thr=thr, n_tail=int(hit.sum()), n_meas=int(m_j.sum()))
    return is_tail, thresholds


class HorvitzThompsonTailSampler:
    """Oversample upper-tail source cells `mult` times per epoch (paired with 1/mult MSE weights)."""

    def __init__(self, is_tail, mult, bs, seed):
        is_tail = np.asarray(is_tail, dtype=bool)
        if mult < 2:
            raise ValueError(f"ht-tail mult must be >= 2, got {mult}")
        self.norm_idx = np.flatnonzero(~is_tail)
        self.tail_idx = np.flatnonzero(is_tail)
        self.pool = np.concatenate([self.norm_idx] + [self.tail_idx] * int(mult))
        if len(self.pool) < bs:
            raise ValueError("HorvitzThompsonTailSampler pool smaller than batch size")
        self.mult = int(mult)
        self.bs = int(bs)
        self.seed = int(seed)
        self.epoch = 0
        self.n_batches = len(self.pool) // self.bs

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 13600 + self.epoch)
        perm = rng.permutation(self.pool)
        for i in range(self.n_batches):
            yield perm[i * self.bs : (i + 1) * self.bs].tolist()
