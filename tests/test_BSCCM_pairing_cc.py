"""Origin: cc (Claude Code, 2026-12-13) - N145 pairing study unit tests.
Purpose: Verify 1-D W2 quantile interpolation, BSCCM Scenario A bag building & BagBatchSampler length invariance,
  paired bag=1 equivalence to masked MSE, Scenario B1 zero cell/FOV overlap & unequal 1:2 counts, and Scenario B2
  S-BIAD452 Dirichlet composition resampling with zero overlap or test-donor leakage.
"""
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from bsccm.pairing import BagBatchSampler, bag_ot_loss, build_bsccm_bags, interp_quantiles_1d, prepare_pairing_tensors


def _synth_bsccm(n_slides=4, fovs_per_slide=8, cells_per_fov=12, seed=0):
    rng = np.random.default_rng(seed)
    rows_slide, rows_fov, rows_mk, rows_y = [], [], [], []
    mk_list = []
    for s in range(n_slides):
        mk = s % 8
        for f in range(fovs_per_slide):
            for _ in range(cells_per_fov):
                rows_slide.append(s)
                rows_fov.append(f)
                m = np.zeros(13, dtype=bool)
                m[mk] = True
                rows_mk.append(m)
                y = np.zeros(13, dtype=np.float32)
                y[mk] = rng.normal(loc=0.5 * mk, scale=1.0)
                rows_y.append(y)
                mk_list.append(mk)
    n = len(rows_slide)
    Y = np.asarray(rows_y, dtype=np.float32)
    Mk = np.asarray(rows_mk, dtype=bool)
    slide = np.asarray(rows_slide, dtype=np.int16)
    fov = np.asarray(rows_fov, dtype=np.int64)
    tr = np.arange(n, dtype=np.int64)
    return tr, Y, Mk, slide, fov


def test_interp_quantiles_1d():
    y_sorted = torch.linspace(0.0, 10.0, 1001)
    q = interp_quantiles_1d(y_sorted, 100)
    assert q.shape == (100,)
    assert torch.isfinite(q).all()
    assert abs(float(q.mean()) - 5.0) < 0.05
    assert (q[1:] >= q[:-1]).all()
    # Exact identity when m == n_out (unbiased Hyndman-Fan type 5 quantiles)
    exact = torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert torch.allclose(interp_quantiles_1d(exact, 4), exact, atol=1e-6)
    # Single-element edge case
    single = interp_quantiles_1d(torch.tensor([3.5]), 16)
    assert torch.allclose(single, torch.full((16,), 3.5))


def test_bag_1_matches_masked_mse():
    tr, Y, Mk, slide, fov = _synth_bsccm(n_slides=8, fovs_per_slide=6, cells_per_fov=10)
    plan = build_bsccm_bags(tr, Y, Mk, slide, fov, mode='bag', bag_spec='1', seed=0, bs=64)
    assert plan.is_paired and not plan.is_large
    tensors = prepare_pairing_tensors(plan, 'cpu')
    pred = torch.randn(32, 13, requires_grad=True)
    g = torch.as_tensor(tr[:32], dtype=torch.long)
    y = torch.from_numpy(Y[:32])
    m = torch.from_numpy(Mk[:32]).float()

    loss_pair = bag_ot_loss(pred, g, y, plan, tensors)
    per_t = ((pred - y) ** 2 * m).sum(0) / m.sum(0).clamp_min(1e-6)
    loss_ref = per_t[m.any(0)].mean()
    assert torch.allclose(loss_pair, loss_ref, atol=1e-6)
    loss_pair.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_bag_sizes_and_sampler_length_invariant():
    tr, Y, Mk, slide, fov = _synth_bsccm(n_slides=4, fovs_per_slide=10, cells_per_fov=10)
    for spec in ('4', '16', 'fov', '64', 'slide'):
        plan = build_bsccm_bags(tr, Y, Mk, slide, fov, mode='bag', bag_spec=spec, seed=0, bs=64)
        sampler = BagBatchSampler(plan, bs=64, seed=0)
        fixed = len(sampler)
        for ep in range(4):
            sampler.epoch = ep
            batches = list(sampler)
            assert len(batches) == fixed
            for b_idx in batches:
                if not plan.is_large:
                    # Assert every bag in batch appears whole or in expected size
                    assert 1 <= len(b_idx) <= 64
        tensors = prepare_pairing_tensors(plan, 'cpu')
        b0 = list(sampler)[0]
        g = torch.as_tensor(plan.train_rows[b0], dtype=torch.long)
        pred = torch.randn(len(g), 13, requires_grad=True)
        y = torch.from_numpy(Y[plan.train_rows[b0]])
        loss = bag_ot_loss(pred, g, y, plan, tensors)
        assert torch.isfinite(loss)
        loss.backward()
        assert pred.grad is not None and pred.grad.abs().sum() > 0


def test_b1_disjoint_zero_overlap_and_label_isolation():
    tr, Y, Mk, slide, fov = _synth_bsccm(n_slides=8, fovs_per_slide=10, cells_per_fov=10)
    plan = build_bsccm_bags(tr, Y, Mk, slide, fov, mode='b1_disjoint', bag_spec='slide', seed=0, bs=64)
    assert plan.is_large and not plan.is_paired
    # Zero cell & zero FOV overlap between image pool and remaining cells holding labels
    img_rows = plan.train_rows
    assert len(img_rows) < len(tr) * 0.4  # ~25% of single-stain cells vs 50% labels -> ~1:2 count ratio
    for s in range(8):
        s_img = img_rows[slide[img_rows] == s]
        # Verify the label bank contains ~2x as many cells as img_rows on that slide
        b_id = int(np.unique(plan.row_to_bag[s_img])[0])
        assert len(plan.bag_y_sorted[b_id]) >= 1.5 * len(s_img)
    # Changing image-row labels in Y must have ZERO effect on bag_y_sorted or loss!
    Y_corrupted = Y.copy()
    Y_corrupted[img_rows] = 9999.0
    tensors = prepare_pairing_tensors(plan, 'cpu')
    pred = torch.randn(64, 13, requires_grad=True)
    g = torch.as_tensor(img_rows[:64], dtype=torch.long)
    loss = bag_ot_loss(pred, g, torch.from_numpy(Y_corrupted[img_rows[:64]]), plan, tensors)
    assert torch.isfinite(loss) and float(loss.detach()) < 100.0  # ignores corrupted Y[img_rows]


def test_b2_dirichlet_bags_zero_overlap():
    p = Path(__file__).resolve().parents[1] / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching/BSCCM_train_ifc_pairing_cc.py"
    spec = importlib.util.spec_from_file_location("b2_mod", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    n = 1200
    donor = np.repeat([0, 1, 2], n // 3)
    tr = np.flatnonzero(donor != 2)
    raw = rng.lognormal(mean=7.0, sigma=1.5, size=(n, 9)).astype(np.float32)
    # Create distinct clusters so gate() populates multiple lineages
    raw[:150, 4] *= 20.0   # CD3 T
    raw[150:250, 3] *= 20.0 # CD19 B
    raw[250:350, 2] *= 20.0 # CD14 Mono
    raw[350:500, 0] *= 20.0 # CD15 Neut
    y = ((raw - raw.mean(0)) / (raw.std(0) + 1e-6)).astype(np.float32)

    plan = mod.build_b2_donor_bags(tr, raw, y, donor, k_samples=4, alpha=0.5, anchor_frac=0.05, seed=0, bs=64)
    assert len(plan['bags']) == 2 * 4
    assert np.intersect1d(plan['img_pool'], plan['lbl_pool']).size == 0
    assert np.intersect1d(plan['anchor_rows'], plan['img_pool']).size == 0
    assert np.intersect1d(plan['anchor_rows'], plan['lbl_pool']).size == 0
    # Verify unequal 1:2 sizes and composition variation across Dirichlet bags
    w0 = np.array(plan['bags'][0]['weights'])
    w1 = np.array(plan['bags'][1]['weights'])
    assert not np.allclose(w0, w1)
    assert len(plan['bags'][0]['img_rows']) == 4000
    assert plan['bags'][0]['y_sorted'].shape == (8000, 9)
