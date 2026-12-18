"""Origin: cc (Claude Code, 2026-12-18) - Unit tests for bsccm/unpaired_ot.py (GW, Fused-GW, SWD, k-means)."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from bsccm.unpaired_ot import entropic_gw, kmeans_prototypes, sinkhorn_log, sliced_wasserstein_loss


def test_sinkhorn_marginals():
    rng = np.random.default_rng(0)
    C = rng.uniform(0.0, 2.0, size=(20, 30))
    a = rng.dirichlet(np.ones(20) * 3.0)
    b = rng.dirichlet(np.ones(30) * 3.0)
    T = sinkhorn_log(C, a, b, eps=0.05, n_iter=120)
    assert np.allclose(T.sum(1), a, atol=1e-4)
    assert np.allclose(T.sum(0), b, atol=1e-4)


def test_gw_recovers_asymmetric_clusters_zero_paired():
    rng = np.random.default_rng(1)
    # 5 clusters with distinct sizes & distinct 9D pairwise geometry, embedded via random orthogonal rotations
    sizes = [180, 120, 80, 50, 30]
    true_cy = rng.normal(0.0, 2.5, size=(5, 9))
    Q_rot, _ = np.linalg.qr(rng.normal(size=(12, 9)))
    true_cx = true_cy @ Q_rot.T  # non-aligned rotated 12D geometry

    Xs, Ys, lx, ly = [], [], [], []
    for k, nk in enumerate(sizes):
        Xs.append(true_cx[k] + rng.normal(0.0, 0.25, size=(nk, 12)))
        Ys.append(true_cy[k] + rng.normal(0.0, 0.20, size=(nk, 9)))
        lx.append(np.full(nk, k))
        ly.append(np.full(nk, k))
    X = np.vstack(Xs).astype(np.float32)
    Y = np.vstack(Ys).astype(np.float32)
    lx = np.concatenate(lx)
    ly = np.concatenate(ly)

    cx, lab_x, px = kmeans_prototypes(X, n_proto=25, seed=0)
    cy, lab_y, py = kmeans_prototypes(Y, n_proto=25, seed=1)
    T, _ = entropic_gw(cdist(cx, cx), cdist(cy, cy), px, py, eps=0.005, max_iter=80, n_random_restarts=12, seed=0)
    # Transfer Y centroids via GW barycentric projection and evaluate correlation on X's true labels Y_oracle
    Y_hat = (T @ cy) / np.maximum(px[:, None], 1e-12)
    Y_pred_x = Y_hat[lab_x]
    Y_oracle_x = true_cy[lx]
    rs = [float(np.corrcoef(Y_pred_x[:, j], Y_oracle_x[:, j])[0, 1]) for j in range(9)]
    assert np.mean(rs) > 0.90, f"GW failed asymmetric cluster recovery: mean r={np.mean(rs):.3f}"


def test_fused_gw_breaks_symmetric_ambiguity_with_tiny_anchors():
    rng = np.random.default_rng(2)
    # Completely symmetric 4 equal-size clusters (pure GW cannot distinguish permutations; tiny anchors break symmetry!)
    C_geom = np.eye(4, 9) * 3.0
    sizes = [100, 100, 100, 100]
    Xs = np.vstack([C_geom[k, :6] + rng.normal(0.0, 0.2, (sizes[k], 6)) for k in range(4)]).astype(np.float32)
    Ys = np.vstack([C_geom[k] + rng.normal(0.0, 0.2, (sizes[k], 9)) for k in range(4)]).astype(np.float32)
    cx, lab_x, px = kmeans_prototypes(Xs, n_proto=8, seed=0)
    cy, lab_y, py = kmeans_prototypes(Ys, n_proto=8, seed=1)

    # 1 anchor point per cluster (4 anchors total = 1%) mapping X cluster -> Y space
    M_fuse = np.ones((len(cx), len(cy)), dtype=np.float64) * 5.0
    for k in range(4):
        idx_k = np.flatnonzero(np.arange(400) // 100 == k)[0]
        px_k = lab_x[idx_k]
        M_fuse[px_k] = cdist(cy[lab_y[idx_k]][None, :], cy)[0]
    T, _ = entropic_gw(cdist(cx, cx), cdist(cy, cy), px, py, eps=0.01, M_fuse=M_fuse, alpha=0.5, seed=0)
    Y_hat = ((T @ cy) / np.maximum(px[:, None], 1e-12))[lab_x]
    Y_oracle = np.vstack([np.repeat(C_geom[k][None, :], sizes[k], axis=0) for k in range(4)])
    rs = [float(np.corrcoef(Y_hat[:, j], Y_oracle[:, j])[0, 1]) for j in range(4)]
    assert np.mean(rs) > 0.95, f"Fused-GW failed symmetric ambiguity resolution: mean r={np.mean(rs):.3f}"


def test_sliced_wasserstein_matches_bimodal_distribution():
    torch.manual_seed(0)
    y_true = torch.cat([torch.randn(128, 9) * 0.3 - 1.5, torch.randn(96, 9) * 0.3 + 2.0], dim=0)
    y_pred = torch.nn.Parameter(torch.randn(200, 9))
    opt = torch.optim.Adam([y_pred], lr=0.1)
    loss0 = float(sliced_wasserstein_loss(y_pred, y_true, n_proj=64).item())
    for _ in range(80):
        opt.zero_grad()
        loss = sliced_wasserstein_loss(y_pred, y_true, n_proj=64)
        loss.backward()
        opt.step()
    loss1 = float(sliced_wasserstein_loss(y_pred, y_true, n_proj=64).item())
    assert np.isfinite(loss1) and loss1 < 0.25 * loss0
