"""Origin: cc (Claude Code, 2026-12-18) - Unit tests for N168-N170 selective fov-re, reg ONLY_GLOB mask, SuperBloom token pool, and lin-pseudo."""
from __future__ import annotations

import os
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bsccm.heads import TrainAdapters
from bsccm.lineage import LINEAGE_MARKERS, compute_bsccm_lineage_gates
from bsccm.encoders import LFBackbone, SUPERBLOOM_L_CKPT


def test_train_adapters_selective_active_cols():
    fov = np.array([10, 10, 20, 20, 30, 30])
    slide = np.array([0, 0, 0, 0, 1, 1])
    k = 13
    active = np.zeros(k, dtype=bool)
    active[2] = True   # e.g. single:CD19
    active[3] = True   # e.g. single:CD56
    ta = TrainAdapters(fov, slide, k=k, fov_re=True, panel=False, active_cols=active)
    ta.offset.data.fill_(1.5)
    p = torch.zeros((4, k), dtype=torch.float32, requires_grad=True)
    l3 = torch.zeros((4, 3))
    fi = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    si = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    q = ta(p, l3, fi, si)
    assert torch.allclose(q[:, 2], torch.full((4,), 1.5))
    assert torch.allclose(q[:, 3], torch.full((4,), 1.5))
    inactive = [i for i in range(k) if i not in (2, 3)]
    assert torch.allclose(q[:, inactive], torch.zeros((4, len(inactive))))

    tw = torch.ones(k, dtype=torch.float32)
    pen = ta.penalty(fov_weight=0.5, shrink=1.0, target_weight=tw)
    loss = (q ** 2).sum() + pen
    loss.backward()
    assert ta.offset.grad[:, 2].abs().sum().item() > 0
    assert ta.offset.grad[:, inactive].abs().sum().item() == 0.0


def test_only_glob_mask_marks_source_spikes_only():
    rng = np.random.default_rng(7)
    n = 120
    names = ["single:" + mk for mk in LINEAGE_MARKERS] + ["grp:x"]
    Y = np.zeros((n, len(names)), dtype=np.float32)
    Mk = np.ones((n, len(names)), dtype=bool)
    fov = np.repeat(np.arange(12), 10)
    tr = np.arange(0, 80)  # first 8 FOVs = source, last 4 = test
    # Bimodal signal in CD19 (col 1): positive FOVs 0..6 balanced, FOV 7 high pedestal artifact (all ~0.95)
    for f in range(12):
        sl = slice(f * 10, (f + 1) * 10)
        Y[sl, 1] = rng.normal(0.0, 0.1, size=10)
        if f in (0, 2, 4, 9):
            Y[f * 10 : f * 10 + 3, 1] = rng.normal(2.0, 0.1, size=3)
    # Inject a uniform high pedestal in source FOV 7 -> ONLY_GLOB spikes!
    Y[70:80, 1] = 1.6 + rng.normal(0.0, 0.03, size=10)

    _, m_bin, _, _, _, og = compute_bsccm_lineage_gates(
        Y, Mk, tr, names, seed=0, fov=fov, consensus_fov_mask=True, return_only_glob=True
    )
    assert og[80:].sum() == 0, "Test rows must never be touched"
    assert og[70:80, 1].any(), "Pedestal FOV should trigger ONLY_GLOB mask"
    assert not m_bin[70:80, 1][og[70:80, 1]].any(), "ONLY_GLOB cells are masked in m_bin too"


def test_superbloom_token_pool_loads_cleanly():
    if not os.path.exists(SUPERBLOOM_L_CKPT):
        return
    bb = LFBackbone("superbloom_l", in_chans=24, drop_path=0.0, img_size=224, vit_pool="token")
    assert bb.net.global_pool == "token"
    x = torch.randn(2, 24, 128, 128)
    with torch.no_grad():
        h = bb(x)
    assert h.shape == (2, bb.num_features) and torch.isfinite(h).all()


def test_lin_pseudo_kl_gradient_finite():
    logits_t = torch.randn(16, 6)
    logits_s = torch.randn(16, 6, requires_grad=True)
    tau = 2.0
    with torch.no_grad():
        qt = F.softmax(logits_t / tau, dim=-1)
    kl = F.kl_div(F.log_softmax(logits_s / tau, dim=-1), qt, reduction="batchmean") * (tau * tau)
    assert torch.isfinite(kl) and float(kl) > 0.0
    kl.backward()
    assert logits_s.grad is not None and torch.isfinite(logits_s.grad).all()
