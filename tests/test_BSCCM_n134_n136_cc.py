"""Origin: cc (Claude Code, 2026-12-09) - Unit tests for N134 & N136 (bsccm/n133_portfolio.py).
Purpose: Verify within-FOV offset invariance of GAR loss, EMA swap/restore/checkpointing,
multi-slide CORAL zero-at-equality & HT-weight unbiasedness, 2D-FFT low-freq amplitude mixing
phase & high-freq preservation, and Horvitz-Thompson tail sampler exact MSE unbiasedness.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn
from bsccm.n133_portfolio import (
    within_fov_gar_loss,
    ModelEMA,
    slide_coral_loss,
    fft_style_mix,
    compute_ht_tail_mask,
    HorvitzThompsonTailSampler,
)


def test_within_fov_gar_offset_invariance_and_grads():
    torch.manual_seed(0)
    B, K = 64, 5
    fov = torch.repeat_interleave(torch.arange(4), 16)
    p = torch.randn(B, K, requires_grad=True)
    y = torch.randn(B, K)
    m = torch.ones(B, K, dtype=torch.bool)
    m[:, 4] = False  # completely unmeasured target
    tw = torch.ones(K)

    loss0 = within_fov_gar_loss(p, y, m, fov, tw, min_n=4)
    loss0.backward()
    assert torch.isfinite(loss0) and torch.isfinite(p.grad).all()

    # Add huge arbitrary per-FOV x per-target additive offsets to BOTH y and p
    b_y = torch.randn(4, K) * 50.0
    b_p = torch.randn(4, K) * 30.0
    p2 = (p.detach() + b_p[fov]).requires_grad_(True)
    y2 = y + b_y[fov]
    loss1 = within_fov_gar_loss(p2, y2, m, fov, tw, min_n=4)
    assert abs(float(loss1) - float(loss0)) < 1e-4

    # Constant predictions -> zero variance, must still have finite grad
    p_const = torch.zeros(B, K, requires_grad=True)
    loss_c = within_fov_gar_loss(p_const, y, m, fov, tw, min_n=4)
    loss_c.backward()
    assert torch.isfinite(loss_c) and torch.isfinite(p_const.grad).all()

    # All FOVs < min_n -> exact zero loss
    fov_small = torch.arange(B)
    loss_zero = within_fov_gar_loss(p.detach(), y, m, fov_small, tw, min_n=4)
    assert float(loss_zero) == 0.0

    # N137 cos_w=0.0: pure centered MSE, still strictly offset-invariant, strictly smaller than cos_w=0.5 when imperfectly aligned
    l_cmse0 = within_fov_gar_loss(p.detach(), y, m, fov, tw, min_n=4, cos_w=0.0)
    l_cmse1 = within_fov_gar_loss(p.detach() + b_p[fov], y + b_y[fov], m, fov, tw, min_n=4, cos_w=0.0)
    assert abs(float(l_cmse0) - float(l_cmse1)) < 1e-4
    # Exact 0 when p == y + arbitrary FOV offset
    l_exact = within_fov_gar_loss(y + b_p[fov], y, m, fov, tw, min_n=4, cos_w=0.0)
    assert float(l_exact) < 1e-6


def test_model_ema_update_apply_and_state():
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(8, 4), nn.BatchNorm1d(4))
    w0 = m[0].weight.detach().clone()
    ema = ModelEMA(m, decay=0.9)
    with torch.no_grad():
        m[0].weight.add_(2.0)
    w1 = m[0].weight.detach().clone()
    ema.update(m)
    # Warmup decay at step 1 is min(0.9, 2/11)
    d1 = 2.0 / 11.0
    expected = d1 * w0 + (1.0 - d1) * w1
    with ema.apply_to(m):
        assert torch.allclose(m[0].weight, expected, atol=1e-6)
    # Restored exactly after context manager exits
    assert torch.allclose(m[0].weight, w1, atol=1e-6)
    # Checkpoint round-trip
    sd = ema.state_dict()
    ema2 = ModelEMA(m, decay=0.5)
    ema2.load_state_dict(sd)
    assert ema2.updates == 1 and ema2.decay == 0.9
    assert torch.allclose(ema2.shadow["0.weight"], expected, atol=1e-6)


def test_slide_coral_equality_shift_and_ht_unbiased():
    torch.manual_seed(2)
    h_base = torch.randn(16, 32)
    h_eq = torch.cat([h_base, h_base], 0).requires_grad_(True)
    slides = torch.cat([torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long)])
    l_eq = slide_coral_loss(h_eq, slides, min_n=8)
    assert float(l_eq) < 1e-6

    # Shift slide 1 mean & scale
    h_sh = torch.cat([h_base, h_base * 1.5 + 1.0], 0).requires_grad_(True)
    l_sh = slide_coral_loss(h_sh, slides, min_n=8)
    l_sh.backward()
    assert float(l_sh) > 0.1 and torch.isfinite(h_sh.grad).all()

    # Exact HT weighting: duplicating row 0 four times with weight 0.25 must match unweighted population!
    h_dup = torch.cat([h_base[:1].repeat(4, 1), h_base[1:], h_base * 1.5 + 1.0], 0)
    s_dup = torch.cat([torch.zeros(19, dtype=torch.long), torch.ones(16, dtype=torch.long)])
    w_dup = torch.cat([torch.full((4,), 0.25), torch.ones(15), torch.ones(16)])
    l_ht = slide_coral_loss(h_dup, s_dup, sample_weight=w_dup, min_n=8)
    assert abs(float(l_ht) - float(l_sh.detach())) < 1e-5


def test_fft_style_mix_preserves_phase_and_high_freq():
    torch.manual_seed(3)
    B, C, H, W = 16, 4, 32, 32
    x = torch.randn(B, C, H, W)
    # Same slide -> exact identity
    same_slide = torch.zeros(B, dtype=torch.long)
    x_same = fft_style_mix(x, same_slide, p=1.0, rad=6, gen=torch.Generator().manual_seed(7))
    assert torch.equal(x, x_same)

    # Different slides -> low freq changes, high freq & phase preserved!
    slides = torch.arange(B) % 4
    x_mix = fft_style_mix(x, slides, p=1.0, rad=6, gen=torch.Generator().manual_seed(7))
    assert not torch.allclose(x, x_mix)

    X0 = torch.fft.rfft2(x, norm="ortho")
    X1 = torch.fft.rfft2(x_mix, norm="ortho")
    fy = torch.fft.fftfreq(H, d=1.0 / H)
    fx = torch.fft.rfftfreq(W, d=1.0 / W)
    r2 = fy[:, None].square() + fx[None, :].square()
    high = r2 > 36.0
    # High frequencies untouched
    assert torch.allclose(X0[:, :, high], X1[:, :, high], atol=1e-5)
    # Phase untouched where amplitude is nontrivial
    big = X0.abs() > 1e-3
    phase_diff = torch.angle(X1[big] * X0[big].conj()).abs()
    assert float(phase_diff.max()) < 1e-4


def test_ht_tail_sampler_exact_unbiased_mse():
    rng = np.random.default_rng(42)
    N = 1000
    names = ["single:CD123", "grp:CD45", "autofl"]
    Y = np.zeros((N, 3), np.float32)
    Y[:, 0] = rng.standard_normal(N)
    Y[:, 1] = rng.standard_normal(N) * 10.0  # grp must NOT trigger tail mask
    Mk = np.ones((N, 3), dtype=bool)
    tr = np.arange(N)

    is_tail, meta = compute_ht_tail_mask(Y, Mk, tr, names, q=0.98)
    assert is_tail.sum() == 20 and list(meta.keys()) == ["single:CD123"]

    # Arbitrary per-cell squared error, 10x larger in the upper tail
    err2 = np.where(is_tail, 10.0 + rng.uniform(0, 2, N), 0.5 + rng.uniform(0, 1, N))
    true_mse = float(err2.mean())

    mult = 4
    w = np.where(is_tail, 1.0 / mult, 1.0)
    sampler = HorvitzThompsonTailSampler(is_tail, mult=mult, bs=64, seed=0)
    ests = []
    for ep in range(40):
        sampler.epoch = ep
        for idx in sampler:
            ests.append(float((err2[idx] * w[idx]).sum() / w[idx].sum()))
    mc_mse = float(np.mean(ests))
    assert abs(mc_mse - true_mse) < 0.01, f"HT MSE biased: {mc_mse} vs {true_mse}"
