"""Origin: cc (Claude Code, 2026-12-11) - Unit tests for bsccm/lineage.py (N140).
Purpose: Verify strictly-tr lineage gate fitting (zero test-draw leakage), masked focal BCE zero
gradients on unmeasured targets, within-slide pairwise AUROC shift invariance & empty-positive safety,
S-BIAD452 5-lineage mutual exclusivity, and external CE -1 ignoring.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from bsccm.lineage import (
    LINEAGE_MARKERS,
    gmm_valley_threshold,
    compute_bsccm_lineage_gates,
    compute_ifc_lineage_labels,
    masked_focal_bce,
    within_slide_pairwise_auc_loss,
    ext_lineage_ce,
    multilabel_logit_adjusted_focal,
    complementary_lineage_nll,
    ResMLPHead,
)


def test_compute_bsccm_lineage_gates_strict_tr_only():
    rng = np.random.default_rng(0)
    N = 400
    names = ["single:" + m for m in LINEAGE_MARKERS] + ["grp:CD45", "autofl"]
    Y = rng.normal(0.0, 0.3, size=(N, len(names))).astype(np.float32)
    Mk = np.zeros((N, len(names)), dtype=bool)
    tr = np.arange(0, 300)
    ev = np.arange(300, 400)
    # Single-antibody layout: 50 tr cells per marker; set massive poison values in ev!
    for j in range(6):
        s = tr[j * 50 : (j + 1) * 50]
        Mk[s, j] = True
        Y[s[:5], j] += 4.0
    Mk[ev, :6] = True
    Y[ev, :6] = 1e6  # Poison ev! Thresholds must NOT see ev.

    yb, mb, pw, cols, meta = compute_bsccm_lineage_gates(Y, Mk, tr, names, seed=0)
    assert cols == list(range(6))
    assert mb[ev].sum() == 0 and (yb[ev] == 0).all()
    assert np.isfinite(pw).all() and (pw >= 1.0).all() and (pw <= 20.0).all()
    for nm, info in meta.items():
        assert abs(info["threshold"]) < 5.0, f"threshold leaked ev: {nm} {info}"
        assert info["n_pos"] >= 3


def test_masked_focal_bce_masks_unmeasured():
    torch.manual_seed(1)
    B, C = 32, 6
    logits = torch.randn(B, C, requires_grad=True)
    y_bin = (torch.rand(B, C) > 0.8).float()
    m_bin = torch.zeros(B, C, dtype=torch.bool)
    m_bin[:16, :4] = True  # lineages 4, 5 absent; rows 16..31 unmeasured
    pw = torch.full((C,), 5.0)

    loss = masked_focal_bce(logits, y_bin, m_bin, pw, gamma=1.5)
    loss.backward()
    assert torch.isfinite(loss) and float(loss) > 0.0
    assert (logits.grad[16:] == 0).all()
    assert (logits.grad[:, 4:] == 0).all()


def test_within_slide_pairwise_auc_shift_invariance_and_monotone():
    torch.manual_seed(2)
    B, C = 24, 6
    scores = torch.randn(B, C, requires_grad=True)
    y_bin = torch.zeros(B, C)
    m_bin = torch.zeros(B, C, dtype=torch.bool)
    # Column 0 has pos + neg; Column 1 has ONLY neg (must safely skip without NaN)
    m_bin[:12, 0] = True; y_bin[:3, 0] = 1.0
    m_bin[12:, 1] = True

    l0 = within_slide_pairwise_auc_loss(scores, y_bin, m_bin, tau=1.0)
    l0.backward()
    assert torch.isfinite(l0) and torch.isfinite(scores.grad).all()
    assert (scores.grad[:, 1:] == 0).all()

    # Slide-level constant shift on all cells of column 0 cannot change pairwise differences
    shifts = torch.tensor([100.0, -50.0, 0.0, 0.0, 0.0, 0.0])
    l1 = within_slide_pairwise_auc_loss(scores.detach() + shifts[None, :], y_bin, m_bin, tau=1.0)
    assert abs(float(l1) - float(l0)) < 1e-5

    # Pushing positives way above negatives lowers loss monotonically
    s_good = scores.detach().clone()
    s_good[:3, 0] += 8.0
    l_good = within_slide_pairwise_auc_loss(s_good, y_bin, m_bin, tau=1.0)
    assert float(l_good) < float(l0) * 0.25


def test_compute_ifc_lineage_labels_and_ce():
    rng = np.random.default_rng(3)
    N = 600
    names = ["CD15", "Siglec8", "CD14", "CD19", "CD3", "CD45", "CD4", "CD56", "CD8"]
    Y = rng.normal(-2.0, 0.2, size=(N, 9)).astype(np.float32)
    tr = np.arange(500)
    # Construct clean non-overlapping positives + 1 ambiguous double-positive row
    Y[:80, names.index("CD3")] = 3.0
    Y[80:120, names.index("CD19")] = 3.0
    Y[120:150, names.index("CD56")] = 3.0
    Y[150:200, names.index("CD14")] = 3.0
    Y[200:350, names.index("CD15")] = 3.0
    # Ambiguous cell (both CD3 and CD19 positive) -> must be -1!
    Y[0, names.index("CD19")] = 3.0
    # Eosinophil (CD15 + Siglec8) -> must be -1!
    Y[200, names.index("Siglec8")] = 4.0

    y_cls5, w, meta = compute_ifc_lineage_labels(Y, names, tr, seed=0)
    assert y_cls5[0] == -1 and y_cls5[200] == -1
    assert y_cls5[1] == 0 and y_cls5[85] == 1 and y_cls5[125] == 2 and y_cls5[155] == 3 and y_cls5[205] == 4
    assert (y_cls5[500:] == -1).all()
    assert abs(float(w.mean()) - 1.0) < 1e-4

    logits = torch.randn(16, 6, requires_grad=True)
    yt = torch.tensor(y_cls5[[0, 1, 85, 125, 155, 205, 500, 501, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
    ce = ext_lineage_ce(logits, yt, torch.from_numpy(w))
    ce.backward()
    assert torch.isfinite(ce) and (logits.grad[0] == 0).all() and (logits.grad[6] == 0).all()


def test_gmm_valley_filters_left_clamped_spike():
    rng = np.random.default_rng(7)
    neg_clamped = np.full(450, -0.463, dtype=np.float64)
    neg_broad = rng.normal(-0.05, 0.15, size=400)
    pos = rng.normal(1.60, 0.30, size=150)
    y = np.concatenate([neg_clamped, neg_broad, pos])
    thr = gmm_valley_threshold(y, apply_mad_guard=True, seed=0)
    thr_raw = gmm_valley_threshold(y, apply_mad_guard=False, seed=0, clamp_frac=2.0)
    assert thr > thr_raw + 0.15 and 0.30 < thr < 1.20, f"expected filtered threshold > raw ({thr_raw}), got {thr}"


def test_multilabel_logit_adjusted_focal_and_compl7():
    torch.manual_seed(9)
    B = 20
    m_bin = torch.zeros(B, 6, dtype=torch.bool)
    y_bin = torch.zeros(B, 6)
    m_bin[:10, 0] = True; y_bin[:3, 0] = 1.0
    m_bin[10:15, 2] = True; y_bin[10:12, 2] = 1.0
    pw = torch.tensor([4.0, 6.0, 6.0, 4.0, 1.5, 6.0])
    pi6 = torch.tensor([0.15, 0.03, 0.04, 0.15, 0.55, 0.02])
    pi7 = torch.tensor([0.14, 0.03, 0.04, 0.14, 0.52, 0.02, 0.11])

    log6 = torch.randn(B, 6, requires_grad=True)
    lf = multilabel_logit_adjusted_focal(log6, y_bin, m_bin, pw, pi6, tau_la=0.5)
    lf.backward()
    assert torch.isfinite(lf) and (log6.grad[15:] == 0).all()

    log7 = torch.randn(B, 7, requires_grad=True)
    lc = complementary_lineage_nll(log7, y_bin, m_bin, pw, pi7, tau_la=0.5)
    lc.backward()
    assert torch.isfinite(lc) and (log7.grad[15:] == 0).all()

    # Negative examples (rows 3..9, y_bin[:,0]==0) prefer Other class (6) over measured class (0)
    log_bad = torch.zeros(B, 7)
    log_bad[3:10, 0] = 4.0
    log_good = torch.zeros(B, 7)
    log_good[3:10, 6] = 4.0
    assert float(complementary_lineage_nll(log_good, y_bin, m_bin, pw, pi7)) < float(complementary_lineage_nll(log_bad, y_bin, m_bin, pw, pi7))


def test_res_mlp_head_starts_linear_and_trains_nonlinear():
    torch.manual_seed(11)
    head = ResMLPHead(32, 6, hidden=64, dropout=0.0)
    x = torch.randn(10, 32)
    with torch.no_grad():
        assert torch.allclose(head(x), head.linear(x))
    loss = (head(x) ** 2).mean()
    loss.backward()
    assert head.fc2.weight.grad is not None and torch.isfinite(head.fc2.weight.grad).all()
    assert head.fc1.weight.grad is not None and torch.isfinite(head.fc1.weight.grad).all()
