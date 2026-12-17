"""Origin: cc (Claude Code, 2026-12-17) - Unit tests for N165/N166 slide-safe lymphocyte contrastive learning."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from bsccm.lymph_contrast import (
    LymphFeatureQueue,
    LymphProjHead,
    cross_corpus_lymph_supcon,
    within_slide_lymph_contrast,
)


def test_lymph_proj_head_and_queue_wrap():
    torch.manual_seed(0)
    head = LymphProjHead(in_dim=64, hidden=32, out_dim=16)
    h = torch.randn(10, 64, requires_grad=True)
    z = head(h)
    assert z.shape == (10, 16)
    assert torch.allclose(z.norm(dim=-1), torch.ones(10), atol=1e-5)
    z.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    q = LymphFeatureQueue(max_size=5, dim=16)
    # Myeloid (3,4,5) and -1 must be ignored
    y1 = torch.tensor([0, -1, 1, 3, 2, 5], dtype=torch.long)
    q.enqueue(z[:6], y1, True)
    zq, yq, bq = q.get()
    assert len(zq) == 3 and yq.tolist() == [0, 1, 2] and bq.all()
    # Wraparound past max_size=5: slots 3,4 get [2,1], slots 0,1 overwrite with [0,2] -> [0,2,2,2,1]
    q.enqueue(z[6:], torch.tensor([2, 1, 0, 2]), False)
    zq2, yq2, bq2 = q.get()
    assert len(zq2) == 5 and yq2.tolist() == [0, 2, 2, 2, 1] and int(bq2.sum()) == 1


def test_slide_safe_supcon_blocks_bsccm_cross_slide_negatives():
    torch.manual_seed(42)
    # Pure BSCCM batch: T (y=0) and NK (y=2), all is_bsccm=True, NO queue / external samples.
    z_bs = F.normalize(torch.randn(8, 16), dim=-1).requires_grad_(True)
    y_bs = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2], dtype=torch.long)
    loss_bs_only = cross_corpus_lymph_supcon(z_bs, y_bs, True, queue=None, tau=0.1)
    assert float(loss_bs_only.detach()) == 0.0
    g_bs = torch.autograd.grad(loss_bs_only, z_bs, allow_unused=True)[0]
    assert g_bs is None or float(g_bs.abs().max()) == 0.0

    # Mixed BSCCM + external (is_bsccm=False): external NK provides valid slide-safe contrast for BSCCM T!
    z_mix = F.normalize(torch.randn(8, 16), dim=-1).requires_grad_(True)
    y_mix = torch.tensor([0, 0, 2, 2, 0, 0, 2, 2], dtype=torch.long)
    is_bs = torch.tensor([True, True, True, True, False, False, False, False])
    loss_mix = cross_corpus_lymph_supcon(z_mix, y_mix, is_bs, queue=None, tau=0.1)
    assert float(loss_mix.detach()) > 0.0 and torch.isfinite(loss_mix)
    g_mix = torch.autograd.grad(loss_mix, z_mix)[0]
    assert torch.isfinite(g_mix).all() and float(g_mix[:4].abs().max()) > 0.0

    # Queue holding external samples unlocks BSCCM anchor gradients even on a BSCCM-only batch
    q = LymphFeatureQueue(max_size=32, dim=16)
    q.enqueue(F.normalize(torch.randn(6, 16), dim=-1), torch.tensor([0, 0, 1, 1, 2, 2]), False)
    loss_with_q = cross_corpus_lymph_supcon(z_bs, y_bs, True, queue=q, tau=0.1)
    assert float(loss_with_q.detach()) > 0.0
    g_q = torch.autograd.grad(loss_with_q, z_bs)[0]
    assert torch.isfinite(g_q).all() and float(g_q.abs().max()) > 0.0


def test_within_slide_lymph_contrast_prioritizes_hard_lymphocyte_negatives():
    # Single CD56 slide (col=2): rows 0,1 = NK positives; row 2 = hard T lookalike negative; row 3 = easy Neutro negative.
    z_base = torch.zeros(4, 8, dtype=torch.float32)
    z_base[0, 0] = 1.0
    z_base[1, 0] = 0.9; z_base[1, 1] = 0.43589
    # Equal similarity to anchor row 0 for row 2 (hard T neg) and row 3 (easy Neutro neg) along orthogonal axes 2 vs 3!
    z_base[2, 0] = 0.5; z_base[2, 2] = 0.866025
    z_base[3, 0] = 0.5; z_base[3, 3] = 0.866025
    z_in = F.normalize(z_base, dim=-1).requires_grad_(True)

    y_bin = torch.zeros(4, 6)
    y_bin[0:2, 2] = 1.0
    m_bin = torch.zeros(4, 6, dtype=bool)
    m_bin[:, 2] = True

    logits_6 = torch.zeros(4, 6)
    logits_6[2, 0] = 6.0   # row 2 looks strongly like T lymphocyte!
    logits_6[3, 4] = 6.0   # row 3 looks strongly like Neutrophil!

    loss = within_slide_lymph_contrast(z_in, logits_6, y_bin, m_bin, queue=None, tau=0.2)
    assert float(loss.detach()) > 0.0 and torch.isfinite(loss)
    g = torch.autograd.grad(loss, z_in)[0]
    assert float(g[2].norm()) > 3.0 * float(g[3].norm())
