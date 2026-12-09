"""Origin: cc (Claude Code, 2026-12-09) - N129 tests.
Purpose: Unit tests for bsccm/ssl_ext.py (ExtLFDataset, make_ext_views_batch, build_ext_stems,
forward_ext) and multi-corpus / init-encoder additions in scripts/train_ssl_lf.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import timm
import torch

from bsccm.ssl_ext import ExtLFDataset, make_ext_views_batch, build_ext_stems, forward_ext
from bsccm.ssl import ssl_loss


def test_ext_dataset_and_views(tmp_path):
    N = 12
    lf = np.random.default_rng(0).standard_normal((N, 3, 128, 128)).astype(np.float16)
    np.save(tmp_path / 'lf.npy', lf)
    np.savez(tmp_path / 'meta.npz', chan_scale=np.array([0.2, 0.5, 0.7], dtype=np.float32))
    ds = ExtLFDataset(str(tmp_path))
    assert len(ds) == N
    x = torch.stack([ds[i] for i in range(4)])
    gen = torch.Generator().manual_seed(0)
    views = make_ext_views_batch(x, torch.tensor(ds.scale), 2, gen)
    assert len(views) == 2 and views[0].shape == (4, 3, 128, 128)
    assert torch.isfinite(views[0]).all() and not torch.allclose(views[0], views[1])


def test_ext_stems_and_backward():
    model = timm.create_model('convnext_tiny', pretrained=False, in_chans=48, num_classes=0)
    stems = build_ext_stems(model, 2)
    proj = torch.nn.Linear(model.num_features, 32)
    x1 = torch.randn(4, 3, 128, 128)
    x2 = torch.randn(4, 3, 128, 128)
    z1 = proj(forward_ext(model, stems[0], x1))
    z2 = proj(forward_ext(model, stems[0], x2))
    loss, _, _ = ssl_loss([z1, z2], 0.05)
    loss.backward()
    assert stems[0].weight.grad is not None and stems[0].weight.grad.abs().sum() > 0
    assert stems[1].weight.grad is None
    # Shared trunk receives gradient
    assert model.stages[0].blocks[0].conv_dw.weight.grad.abs().sum() > 0
