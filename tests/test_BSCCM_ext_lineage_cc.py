"""Origin: cc (Claude Code, 2026-12-13) - Unit tests for bsccm/ext_lineage.py (N146)."""
import os
import sys
import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bsccm.ext_lineage import ExtLineagePack, masked_ext_lineage_ce, prep_and_augment


def test_masked_ext_lineage_ce_zero_grad_on_inactive_logits():
    """BBBC045 active_cols=(0,1,3,4) must produce exact 0.0 gradient on NK(2) and Baso(5) head weights."""
    torch.manual_seed(0)
    h = torch.randn(16, 32)
    head = nn.Linear(32, 6)
    logits = head(h)
    y = torch.tensor([0, 1, 3, 4] * 4, dtype=torch.long)
    loss = masked_ext_lineage_ce(logits, y, active_cols=(0, 1, 3, 4))
    loss.backward()

    assert head.weight.grad is not None and head.bias.grad is not None
    # Active classes receive non-zero gradient; NK(2) and Baso(5) receive EXACT zero
    for c in (0, 1, 3, 4):
        assert head.weight.grad[c].abs().max().item() > 0.0
    for c in (2, 5):
        assert torch.all(head.weight.grad[c] == 0.0)
        assert float(head.bias.grad[c]) == 0.0


def test_prep_and_augment_resizes_and_finite():
    x = torch.randn(8, 3, 64, 64)
    scale = torch.tensor([[[[0.1]], [[0.1]], [[1.0]]]])
    g = torch.Generator().manual_seed(42)
    out = prep_and_augment(x, scale, g, train=True, target_size=128)
    assert out.shape == (8, 3, 128, 128)
    assert torch.isfinite(out).all()


def test_packed_datasets_split_and_classes():
    w = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    if os.path.exists(os.path.join(w, "external/bbbc045_pack/pack.json")):
        pb = ExtLineagePack("bbbc045", work_dir=w)
        assert set(pb.labels.tolist()) == {0, 1, 3, 4}
        assert len(pb.rows) == 96063
        xb, yb = pb.sample_batch(32, np.random.default_rng(0))
        assert xb.shape == (32, 3, 64, 64) and set(yb.numpy().tolist()) <= {0, 1, 3, 4}

    if os.path.exists(os.path.join(w, "external/guck_3zkvw_pack/pack.json")):
        pg = ExtLineagePack("guck", work_dir=w)
        split_all = np.load(os.path.join(w, "external/guck_3zkvw_pack/split.npy"))
        assert np.all(split_all[pg.rows] == 0), "Guck loader leaked split==1 test_data!"
        assert set(pg.labels.tolist()) == {0, 1, 2, 3, 4, 5}
        xg, yg = pg.sample_batch(30, np.random.default_rng(1))
        assert xg.shape == (30, 3, 64, 64) and len(xg) == 30
