"""Origin: cc (Claude Code, 2026-12-14) - Unit tests for N154 (HiRes RoPE SuperBloom-L) & N155 (selective wf-gar + HLA-DR prior)."""
import os
import sys
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bsccm.coexp import load_coexp_prior
from bsccm.encoders import LFBackbone, SUPERBLOOM_L_CKPT
from bsccm.heads import masked_mean
from bsccm.n133_portfolio import within_fov_gar_loss


@pytest.mark.skipif(not os.path.exists(SUPERBLOOM_L_CKPT), reason="SuperBloom-L weights unavailable")
def test_n154_superbloom_352_rope_grad():
    net = LFBackbone("superbloom_l", in_chans=24, drop_path=0.1, img_size=352)
    assert net.size == 352
    net.net.set_grad_checkpointing(True)
    x = torch.randn(2, 24, 128, 128, requires_grad=True)
    h = net(x)
    assert h.shape == (2, 1024)
    assert torch.isfinite(h).all()
    loss = h.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.isfinite(net.gate.g.grad).all()

    with pytest.raises(ValueError):
        LFBackbone("superbloom_l", in_chans=24, img_size=350)
    with pytest.raises(ValueError):
        LFBackbone("dinobloom_l", in_chans=24, img_size=352)


def test_n155_selective_wf_gar_invariance():
    torch.manual_seed(0)
    B, K = 32, 6
    fov = torch.repeat_interleave(torch.arange(4), 8)
    p = torch.randn(B, K, requires_grad=True)
    y = torch.randn(B, K)
    m = torch.ones(B, K)
    wt = torch.ones(B, K)
    tw = torch.ones(K)

    wf_mask = torch.tensor([False, False, True, True, False, False])
    mw = m * wt
    mse_k = ((p - y).square() * mw).sum(0) / mw.sum(0).clamp_min(1e-6)
    wf_k, wf_ok = within_fov_gar_loss(p, y, m, fov, tw, cos_w=0.0, return_per_target=True)
    assert wf_ok.all()
    comb = torch.where(wf_mask & wf_ok, 0.2 * mse_k + 0.8 * wf_k, mse_k)
    reg = (comb * tw).sum() / tw.sum()

    # Check exact FOV offset invariance on the pure wf_k for targets 2 & 3
    fov_offsets = torch.tensor([1.5, -2.0, 0.7, -0.3])[fov, None]
    y_shift = y.clone()
    y_shift[:, [2, 3]] += fov_offsets
    wf_k_shift, _ = within_fov_gar_loss(p, y_shift, m, fov, tw, cos_w=0.0, return_per_target=True)
    assert torch.allclose(wf_k[[2, 3]], wf_k_shift[[2, 3]], atol=1e-5)

    # Check clean targets match exact global masked_mean MSE term
    full_mse = masked_mean((p - y).square(), m, wt, tw)
    clean_sel = ~wf_mask
    assert torch.allclose(comb[clean_sel].mean(), masked_mean((p[:, clean_sel] - y[:, clean_sel]).square(), m[:, clean_sel], wt[:, clean_sel], tw[clean_sel]), atol=1e-6)

    reg.backward()
    assert torch.isfinite(p.grad).all()


def test_n155_hladr_only_coexp_prior():
    prior_path = os.path.join(
        ROOT,
        ".agent-research/results/N155-fov-noise-invariant-cd19-cd56-loss-and-c/BSCCM_coexp_hladr_only.json",
    )
    names = [
        "autofl", "grp:CD123/HLA-DR", "grp:CD123/HLA-DR/CD14", "grp:CD14",
        "grp:CD16", "grp:CD3/CD19/CD56", "single:CD123", "single:CD14",
        "single:CD16", "single:CD19", "single:CD3", "single:CD45",
        "single:CD56", "single:HLA-DR",
    ]
    prior = load_coexp_prior(prior_path, names, torch.device("cpu"))
    assert prior["targets"] == ["single:HLA-DR"]
