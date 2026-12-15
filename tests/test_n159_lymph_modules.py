"""Origin: cc (Claude Code, 2026-12-15) - Unit tests for N159-N161 lymphocyte modules."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from bsccm.ext_lineage import masked_ext_lineage_ce
from bsccm.lineage import (
    LINEAGE_MARKERS,
    LINEAGE_NAMES,
    CosineResMLPHead,
    HierLymphHead,
    compute_bsccm_lineage_gates,
    compute_cleanet_lineage_labels,
    hier_ext_loss,
    neg_autofl_decorr_loss,
    within_slide_pairwise_auc_loss,
)


def test_consensus_fov_mask_and_reclaim_cd56():
    rng = np.random.default_rng(0)
    N = 1200
    names = ["single:" + mk for mk in LINEAGE_MARKERS]
    Y = np.zeros((N, 6), dtype=np.float32)
    Mk = np.zeros((N, 6), dtype=bool)
    fov = np.repeat(np.arange(N // 6), 6)
    tr = np.arange(N)

    # 200 cells per single-stain slide; sparse positives scattered ~1 per 2 FOVs (matching WBC prevalence)
    for c in range(6):
        s = c * 200
        e = s + 200
        Mk[s:e, c] = True
        vals = rng.normal(0.0, 0.25, size=200)
        pos_mask = (np.arange(200) % 14) == 0
        vals[pos_mask] = rng.normal(3.0, 0.3, size=int(pos_mask.sum()))
        Y[s:e, c] = vals

    # Add 2 whole-FOV offset spikes on CD19 slide (rows 216..227 = exact 2 FOVs of 6 cells each)
    Mk[200:400, 1] = True
    Y[216:228, 1] = 2.0  # all cells in FOV raised equally -> within-FOV residual ~ 0 -> ONLY_GLOB

    # On CD56 (c=2), add realistic FOV background pedestal variation + dim positives in negative-offset FOVs (ONLY_WF)
    fov_drift = np.repeat(rng.normal(0.0, 0.65, size=34), 6)[:200]
    Y[400:600, 2] += fov_drift
    dim_rows = np.array([456, 468, 480])
    for r in dim_rows:
        # Place cell at -0.8 (below global thr), in a -2.3 FOV background -> within-FOV residual +1.5!
        f_id = fov[r]
        Y[fov == f_id, 2] -= 2.3
        Y[r, 2] = -0.8 + rng.normal(0.0, 0.05) + 1.5  # residual +1.5 > thr_wf while abs ~0.7 < thr_glob!

    # On CD16 (c=5), simulate neutrophil-dense FOVs (5/6 cells high)
    for k in range(5):
        Y[1000 + k * 6 : 1000 + k * 6 + 5, 5] = 2.5

    yb_m, mb_m, _, _, meta_m = compute_bsccm_lineage_gates(
        Y, Mk, tr, names, seed=0, pos_w_cap=35.0, fov=fov, consensus_fov_mask=True, reclaim_cd56=False
    )
    assert meta_m["Neutro"]["n_masked_only_glob"] == 0  # CD16 untouched!
    assert meta_m["Mono"]["n_masked_only_glob"] == 0    # CD14 untouched!
    assert meta_m["B"]["n_masked_only_glob"] > 0        # FOV pedestal cells masked out
    assert not mb_m[216:228, 1].any()                   # ONLY_GLOB cells excluded from B loss

    yb_r, mb_r, _, _, meta_r = compute_bsccm_lineage_gates(
        Y, Mk, tr, names, seed=0, pos_w_cap=35.0, fov=fov, consensus_fov_mask=True, reclaim_cd56=True
    )
    assert meta_r["NK"]["reclaimed_cd56"] >= len(dim_rows)
    assert meta_r["NK"]["n_pos"] > meta_m["NK"]["n_pos"]
    nk_scat = np.arange(400, 600)[(np.arange(200) % 14) == 0]
    assert mb_r[nk_scat, 2].all() and (yb_r[nk_scat, 2] > 0.5).all()
    assert mb_r[dim_rows, 2].all() and (yb_r[dim_rows, 2] > 0.5).all()


def test_cosine_and_hier_heads_and_losses():
    torch.manual_seed(0)
    h = torch.randn(16, 64, requires_grad=True)
    cos_head = CosineResMLPHead(64, 6, hidden=32, scale=12.0)
    out = cos_head(h)
    assert out.shape == (16, 6)
    # Scaling weight rows leaves forward output invariant
    with torch.no_grad():
        cos_head2 = CosineResMLPHead(64, 6, hidden=32, scale=12.0)
        cos_head2.load_state_dict(cos_head.state_dict())
        cos_head2.weight.mul_(5.0)
    assert torch.allclose(out.detach(), cos_head2(h.detach()), atol=1e-5)

    hier = HierLymphHead(64, hidden=32, scale=12.0)
    logits_6, c4, f3 = hier.forward_parts(h)
    assert logits_6.shape == (16, 6) and c4.shape == (16, 4) and f3.shape == (16, 3)
    assert torch.allclose(hier(h), logits_6, atol=1e-5)
    # Exact probability factorization: sum_{T,B,NK} p_k == p(Lymph)
    p6 = torch.sigmoid(logits_6)
    pc = torch.softmax(c4, dim=-1)
    assert torch.allclose(p6[:, :3].sum(-1), pc[:, 0], atol=1e-4)

    # LymphoMNIST (0, 1) must produce zero gradient on coarse_4 and fine_3[:, 2] (NK)
    y_lm = torch.tensor([0, 1, 0, 1, -1, 0])
    loss_lm = hier_ext_loss(c4[:6], f3[:6], y_lm, active_cols=(0, 1))
    g_c4, g_f3 = torch.autograd.grad(loss_lm, [c4, f3], retain_graph=True, allow_unused=True)
    assert g_c4 is None
    assert float(g_f3[:, 2].abs().max()) == 0.0
    assert float(g_f3[:4, :2].abs().max()) > 0.0

    # Cleanet (0,1,2,3,5) supervises both coarse and 3-way fine lymphocytes
    y_cl = torch.tensor([0, 1, 2, 3, 5, -1])
    loss_cl = hier_ext_loss(c4[:6], f3[:6], y_cl, active_cols=(0, 1, 2, 3, 5))
    loss_cl.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_hard_neg_auc_and_fov_af_decorr_and_cleanet_labels():
    scores = torch.tensor([[2.0], [0.5], [-3.0]], requires_grad=True)
    yb = torch.tensor([[1.0], [0.0], [0.0]])
    mb = torch.tensor([[True], [True], [True]])
    loss_u = within_slide_pairwise_auc_loss(scores, yb, mb, tau=1.0, hard_neg_tau=0.0)
    g_u = torch.autograd.grad(loss_u, scores, retain_graph=True)[0]
    loss_h = within_slide_pairwise_auc_loss(scores, yb, mb, tau=1.0, hard_neg_tau=0.5)
    g_h = torch.autograd.grad(loss_h, scores)[0]
    # Hard negative (row 1 = 0.5) receives larger gradient share under hard_neg_tau than easy negative (row 2 = -3.0)
    assert abs(float(g_h[1, 0])) > abs(float(g_u[1, 0]))

    # FOV-mean autofl decorrelation
    af = torch.linspace(-1.0, 1.0, 20)
    l6_corr = torch.zeros((20, 6), requires_grad=True)
    l6_in = l6_corr + torch.stack([af * 2.0] + [torch.zeros_like(af)] * 5, dim=1)
    y6 = torch.zeros((20, 6))
    m6 = torch.ones((20, 6), dtype=bool)
    d_loss = neg_autofl_decorr_loss(l6_in, y6, m6, af, cols=(0,))
    assert float(d_loss.detach()) > 0.99

    # Cleanet 5-lineage labels
    rng = np.random.default_rng(7)
    N = 300
    cl_names = ["CD45", "CD123", "CD19", "CD56", "CD14", "HLA-DR", "CD3"]
    iraw = rng.normal(200.0, 50.0, size=(N, 7)).astype(np.float32)
    # Create clean separated subpopulations for T(0..99), B(100..139), NK(140..179), Mono(180..259), Baso(260..299)
    iraw[0:100, 6] = 80000.0     # CD3
    iraw[100:140, 2] = 500000.0  # CD19
    iraw[140:180, 3] = 100000.0  # CD56
    iraw[180:260, 4] = 130000.0  # CD14
    iraw[260:300, 1] = 200000.0  # CD123
    sample = np.array(["HD PBMC"] * 150 + ["HD BM 1"] * 150)
    y_cls6, cols, w, meta = compute_cleanet_lineage_labels(iraw, sample, cl_names, np.arange(N), seed=0)
    assert cols == (0, 1, 2, 3, 5)
    assert set(np.unique(y_cls6[y_cls6 >= 0]).tolist()).issubset({0, 1, 2, 3, 5})
    assert sum(meta["counts"].values()) > 200
    assert len(w) == 5 and np.isfinite(w).all()


def test_masked_ext_lineage_ce_ignores_minus_one_and_uses_weights():
    logits = torch.randn((6, 6), dtype=torch.float32, requires_grad=True)
    y_bsccm = torch.tensor([0, -1, 2, 5, -1, 1], dtype=torch.long)
    w = torch.tensor([1.0, 2.0, 1.5, 1.0, 2.5], dtype=torch.float32)
    loss = masked_ext_lineage_ce(logits, y_bsccm, (0, 1, 2, 3, 5), class_weights=w)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    g = torch.autograd.grad(loss, logits)[0]
    assert float(g[:, 4].abs().max()) == 0.0
    assert float(g[[1, 4], :].abs().max()) == 0.0
    assert float(g[[0, 2, 3, 5], :].abs().max()) > 0.0

    # All-(-1) batch yields differentiable zero
    z_loss = masked_ext_lineage_ce(logits, torch.full((6,), -1, dtype=torch.long), (0, 1, 2, 3, 5), class_weights=w)
    assert float(z_loss.item()) == 0.0
    gz = torch.autograd.grad(z_loss, logits)[0]
    assert torch.isfinite(gz).all() and float(gz.abs().max()) == 0.0

    # Valid label outside active_cols raises ValueError
    with pytest.raises(ValueError):
        masked_ext_lineage_ce(logits, torch.tensor([0, 4, -1, 1, 2, 5]), (0, 1, 2, 3, 5), class_weights=w)
