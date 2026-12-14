"""Origin: cc (Claude Code, 2026-12-14) - Unit tests for N156 LymphoMNIST external lineage pack wiring."""
import os
import sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bsccm.ext_lineage import ExtLineagePack, masked_ext_lineage_ce, prep_and_augment


@pytest.mark.skipif(
    not os.path.exists("/p/scratch/hai_1421/bsccm/external/lymphomnist_pack/pack.json"),
    reason="lymphomnist_pack not present",
)
def test_lymphomnist_ext_lineage_pack():
    tr = ExtLineagePack("lymphomnist", eval_split=False)
    ev = ExtLineagePack("lymphomnist", eval_split=True)
    assert tr.active_cols == (0, 1)
    assert tr.class_counts == {"T": 48800, "B": 15200}
    assert ev.class_counts == {"T": 12200, "B": 3800}
    assert np.intersect1d(tr.rows, ev.rows).size == 0

    rng = np.random.default_rng(0)
    xb, yb = tr.sample_batch(32, rng)
    assert xb.shape == (32, 3, 64, 64)
    assert set(yb.tolist()) == {0, 1}
    gen = torch.Generator().manual_seed(1)
    xp = prep_and_augment(xb, tr.chan_scale, gen, train=True, target_size=128)
    assert xp.shape == (32, 3, 128, 128)
    assert torch.isfinite(xp).all()

    logits = torch.randn(32, 6, requires_grad=True)
    loss = masked_ext_lineage_ce(logits, yb, tr.active_cols)
    loss.backward()
    assert torch.isfinite(logits.grad[:, :2]).all()
    assert (logits.grad[:, 2:] == 0).all()
