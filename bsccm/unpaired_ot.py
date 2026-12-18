"""Origin: cc (Claude Code, 2026-12-18) - Unpaired Optimal Transport utilities (Sinkhorn, Entropic/Fused Gromov-Wasserstein, Sliced Wasserstein)."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F


def sinkhorn_log(
    cost: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    eps: float = 0.05,
    n_iter: int = 80,
) -> np.ndarray:
    """Stabilized log-domain Sinkhorn optimal transport returning coupling matrix T of shape (n, m)."""
    C = np.asarray(cost, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = np.maximum(a, 1e-12)
    b = np.maximum(b, 1e-12)
    a /= a.sum()
    b /= b.sum()
    eps = float(max(eps, 1e-4))
    log_a = np.log(a)[:, None]
    log_b = np.log(b)[None, :]
    K = -C / eps
    u = np.zeros((len(a), 1), dtype=np.float64)
    v = np.zeros((1, len(b)), dtype=np.float64)
    for _ in range(int(n_iter)):
        M_u = K + v
        m_u = M_u.max(axis=1, keepdims=True)
        u = log_a - (m_u + np.log(np.exp(M_u - m_u).sum(axis=1, keepdims=True)))
        M_v = K + u
        m_v = M_v.max(axis=0, keepdims=True)
        v = log_b - (m_v + np.log(np.exp(M_v - m_v).sum(axis=0, keepdims=True)))
    T = np.exp(K + u + v)
    T /= np.maximum(T.sum(), 1e-15)
    return T


def _gw_loss_and_grad(
    Cx: np.ndarray,
    Cy: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    T: np.ndarray,
    M_fuse: np.ndarray | None = None,
    alpha: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compute squared-loss (Fused) Gromov-Wasserstein objective and linear cost gradient 2 * C_eff."""
    Cx2p = (Cx * Cx) @ p[:, None]
    Cy2q = (Cy * Cy) @ q[:, None]
    # L = Cx2p + Cy2q^T - 2 * Cx @ T @ Cy
    # Using <T, L> for squared loss L(a,b)=(a-b)^2: gradient wrt T (without factor 2) is L
    cross = Cx @ T @ Cy
    grad_gw = Cx2p + Cy2q.T - 2.0 * cross
    gw_obj = float(np.sum(T * grad_gw))
    if M_fuse is not None and alpha > 0.0:
        fuse_obj = float(np.sum(T * M_fuse))
        obj = (1.0 - alpha) * gw_obj + alpha * fuse_obj
        grad = 2.0 * (1.0 - alpha) * grad_gw + alpha * M_fuse
    else:
        obj = gw_obj
        grad = 2.0 * grad_gw
    return obj, grad


def _fiedler_order_init(Cx: np.ndarray, Cy: np.ndarray, p: np.ndarray, q: np.ndarray) -> list[np.ndarray]:
    """Build deterministic structural spectral order initializations (+1 and -1 sign flips)."""
    def fiedler(C):
        s = float(max(np.median(C), 1e-6))
        W = np.exp(-C / s)
        np.fill_diagonal(W, 0.0)
        d = W.sum(1)
        L = np.diag(d) - W
        _, V = np.linalg.eigh(L)
        return V[:, 1] if V.shape[1] > 1 else V[:, 0]

    fx, fy = fiedler(Cx), fiedler(Cy)
    # Also major degree / centrality order
    deg_x = (Cx * p[None, :]).sum(1)
    deg_y = (Cy * q[None, :]).sum(1)
    inits = []
    # Pairwise costs on normalized rank/spectral coords
    rx = np.argsort(np.argsort(fx)) / max(len(fx) - 1, 1)
    ry = np.argsort(np.argsort(fy)) / max(len(fy) - 1, 1)
    for ry_cand in (ry, 1.0 - ry):
        inits.append(sinkhorn_log((rx[:, None] - ry_cand[None, :]) ** 2, p, q, eps=0.05, n_iter=40))
    dx = (deg_x - deg_x.mean()) / max(deg_x.std(), 1e-6)
    dy = (deg_y - deg_y.mean()) / max(deg_y.std(), 1e-6)
    inits.append(sinkhorn_log((dx[:, None] - dy[None, :]) ** 2, p, q, eps=0.05, n_iter=40))
    inits.append(np.outer(p, q))
    return inits


def entropic_gw(
    Cx: np.ndarray,
    Cy: np.ndarray,
    p: np.ndarray | None = None,
    q: np.ndarray | None = None,
    eps: float = 0.02,
    max_iter: int = 50,
    M_fuse: np.ndarray | None = None,
    alpha: float = 0.0,
    n_random_restarts: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Solve Entropic (or Fused) Gromov-Wasserstein OT via multi-start conditional gradient / Sinkhorn projections.
    Returns `(T, best_gw_obj)` where `T` has shape `(len(Cx), len(Cy))` with marginals `p, q`.
    """
    n, m = len(Cx), len(Cy)
    Cx = np.asarray(Cx, dtype=np.float64)
    Cy = np.asarray(Cy, dtype=np.float64)
    # Normalize distance matrices by median pairwise distance for scale-free matching
    Cx_n = Cx / max(float(np.median(Cx[Cx > 0])) if (Cx > 0).any() else 1.0, 1e-6)
    Cy_n = Cy / max(float(np.median(Cy[Cy > 0])) if (Cy > 0).any() else 1.0, 1e-6)
    p_v = np.full(n, 1.0 / n) if p is None else (np.asarray(p, dtype=np.float64) / np.sum(p))
    q_v = np.full(m, 1.0 / m) if q is None else (np.asarray(q, dtype=np.float64) / np.sum(q))
    M_n = None
    if M_fuse is not None and alpha > 0.0:
        Mf = np.asarray(M_fuse, dtype=np.float64)
        sc = float(np.median(Mf[Mf > 0])) if (Mf > 0).any() else 1.0
        M_n = Mf / max(sc, 1e-6)

    inits = _fiedler_order_init(Cx_n, Cy_n, p_v, q_v)
    if M_n is not None and alpha > 0.0:
        inits.insert(0, sinkhorn_log(M_n, p_v, q_v, eps=max(eps, 0.02), n_iter=60))
    rng = np.random.default_rng(int(seed) + 1720)
    for _ in range(int(n_random_restarts)):
        C_rand = rng.normal(0.0, 1.0, size=(n, m)) ** 2
        inits.append(sinkhorn_log(C_rand, p_v, q_v, eps=0.1, n_iter=25))

    best_T = inits[0]
    best_obj = float("inf")
    for T0 in inits:
        T = T0.copy()
        prev_obj = float("inf")
        for _ in range(int(max_iter)):
            obj, grad = _gw_loss_and_grad(Cx_n, Cy_n, p_v, q_v, T, M_fuse=M_n, alpha=alpha)
            T_new = sinkhorn_log(grad, p_v, q_v, eps=eps, n_iter=60)
            # Backtracking line search or mirror-descent step
            best_step_T = T_new
            best_step_obj, _ = _gw_loss_and_grad(Cx_n, Cy_n, p_v, q_v, T_new, M_fuse=M_n, alpha=alpha)
            for lam in (0.5, 0.25):
                T_cand = (1.0 - lam) * T + lam * T_new
                cand_obj, _ = _gw_loss_and_grad(Cx_n, Cy_n, p_v, q_v, T_cand, M_fuse=M_n, alpha=alpha)
                if cand_obj < best_step_obj:
                    best_step_obj = cand_obj
                    best_step_T = T_cand
            T = best_step_T
            if abs(prev_obj - best_step_obj) < 1e-6:
                obj = best_step_obj
                break
            prev_obj = best_step_obj
            obj = best_step_obj
        if obj < best_obj:
            best_obj = obj
            best_T = T
    return best_T, float(best_obj)


def kmeans_prototypes(X: np.ndarray, n_proto: int = 160, n_iter: int = 25, max_fit: int = 60000, seed: int = 0):
    """Fast normalized numpy/torch k-means clustering returning `(centers, labels, probs)`."""
    X = np.asarray(X, dtype=np.float32)
    N, D = X.shape
    n_proto = min(int(n_proto), N)
    rng = np.random.default_rng(int(seed))
    fit_idx = rng.choice(N, size=min(N, int(max_fit)), replace=False)
    Xf = torch.from_numpy(X[fit_idx])
    init_sel = rng.choice(len(Xf), size=n_proto, replace=False)
    C = Xf[init_sel].clone()
    x2 = (Xf * Xf).sum(1, keepdim=True)
    for _ in range(int(n_iter)):
        c2 = (C * C).sum(1).unsqueeze(0)
        d2 = x2 + c2 - 2.0 * (Xf @ C.t())
        assign = d2.argmin(1)
        counts = torch.bincount(assign, minlength=n_proto).float().unsqueeze(1)
        sums = torch.zeros_like(C)
        sums.index_add_(0, assign, Xf)
        non_empty = counts.squeeze(1) > 0
        C[non_empty] = sums[non_empty] / counts[non_empty]
        if (~non_empty).any():
            re = rng.choice(len(Xf), size=int((~non_empty).sum().item()), replace=True)
            C[~non_empty] = Xf[re]

    # Assign all rows in chunks
    labels = np.empty(N, dtype=np.int64)
    c2 = (C * C).sum(1).unsqueeze(0)
    for st in range(0, N, 20000):
        en = min(st + 20000, N)
        xb = torch.from_numpy(X[st:en])
        d2 = (xb * xb).sum(1, keepdim=True) + c2 - 2.0 * (xb @ C.t())
        labels[st:en] = d2.argmin(1).numpy()
    counts = np.bincount(labels, minlength=n_proto).astype(np.float64)
    # Recompute exact cluster means over ALL points so prototypes are unbiased
    centers = np.zeros((n_proto, D), dtype=np.float64)
    np.add.at(centers, labels, X)
    ok = counts > 0
    centers[ok] /= counts[ok, None]
    probs = counts / max(counts.sum(), 1.0)
    return centers, labels, probs


def sliced_wasserstein_loss(y_pred: torch.Tensor, y_true: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """Differentiable multi-dimensional Sliced Wasserstein-2 loss matching full joint D-dim distributions."""
    D = y_pred.shape[1]
    theta = torch.randn((D, int(n_proj)), device=y_pred.device, dtype=y_pred.dtype)
    theta = F.normalize(theta, dim=0)
    p_proj = torch.sort(y_pred @ theta, dim=0).values
    t_proj = torch.sort(y_true @ theta, dim=0).values
    if len(p_proj) != len(t_proj):
        q = torch.linspace(0.0, 1.0, steps=max(len(p_proj), len(t_proj)), device=y_pred.device, dtype=y_pred.dtype)
        # Linearly resample sorted quantiles onto shared grid
        def _resamp(arr):
            if len(arr) == len(q):
                return arr
            idx = q * (len(arr) - 1)
            lo = idx.floor().long()
            hi = (lo + 1).clamp(max=len(arr) - 1)
            w = (idx - lo.to(arr.dtype)).unsqueeze(1)
            return (1.0 - w) * arr[lo] + w * arr[hi]
        p_proj, t_proj = _resamp(p_proj), _resamp(t_proj)
    return (p_proj - t_proj).square().mean()
