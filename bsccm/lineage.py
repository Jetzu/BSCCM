"""Origin: cc (Claude Code, 2026-12-11) - N140 Direct 6-lineage classification optimization.
Purpose:
  - Derive data-driven 2-component GMM valley (+ 3*MAD sparse-marker guard) lineage gates
    strictly on BSCCM source-draw training rows (zero test-draw data).
  - Derive clean mutually exclusive 5-lineage labels (T, B, NK, Mono, Neutro) strictly on
    S-BIAD452 whole-blood training donors.
  - Provide masked class-balanced focal BCE, within-slide pairwise AUROC surrogate loss
    (zero slide-offset leakage), and external 5-lineage cross-entropy.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

LINEAGE_NAMES = ("T", "B", "NK", "Mono", "Neutro", "Baso/pDC")
LINEAGE_MARKERS = ("CD3", "CD19", "CD56", "CD14", "CD16", "CD123")


def gmm_valley_threshold(y, apply_mad_guard=True, seed=0, clamp_frac=0.15):
    """Exact N097 2-component GMM valley between component means, filtering left-clamped spikes."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) < 20:
        raise ValueError(f"gmm_valley_threshold needs >= 20 values, got {len(y)}")
    # Filter floor-clamped spikes (e.g. b01 CD3 with >35% clamped at min) so GMM does not pin lower mean to clamp.
    unclamped = y[y > y.min() + 1e-3]
    sub = unclamped if ((y <= y.min() + 1e-3).mean() >= clamp_frac and len(unclamped) >= 50) else y
    if len(sub) > 20000:
        rng = np.random.default_rng(seed)
        sub = sub[rng.choice(len(sub), 20000, replace=False)]
    g = GaussianMixture(2, random_state=seed).fit(sub[:, None])
    lo, hi = np.sort(g.means_.ravel())
    xs = np.linspace(lo, hi, 400)
    t = float(xs[np.argmin(g.score_samples(xs[:, None]))])
    if apply_mad_guard:
        med = float(np.median(y))
        mad = float(np.median(np.abs(y - med)))
        t = max(t, med + 3.0 * 1.4826 * mad)
    return t


def compute_bsccm_lineage_gates(Y, Mk, tr, names, seed=0, pos_w_cap=20.0):
    """Fit binary positive/negative lineage gates STRICTLY on source-draw rows tr.

    Returns (y_bin [N, 6] float32, m_bin [N, 6] bool, pos_weight [6] float32, reg_cols, meta dict).
    Non-tr rows in (y_bin, m_bin) stay 0 / False so test-draw data never enters thresholds or training.
    """
    N = len(Y)
    names_l = [str(n) for n in names]
    reg_cols = [names_l.index("single:" + mk) for mk in LINEAGE_MARKERS]
    y_bin = np.zeros((N, 6), dtype=np.float32)
    m_bin = np.zeros((N, 6), dtype=bool)
    pos_w = np.ones(6, dtype=np.float32)
    meta = {}
    for c, (nm, mk, j) in enumerate(zip(LINEAGE_NAMES, LINEAGE_MARKERS, reg_cols)):
        valid = Mk[tr, j] & np.isfinite(Y[tr, j])
        rows_c = tr[valid]
        vals = Y[rows_c, j].astype(np.float64)
        thr = gmm_valley_threshold(vals, apply_mad_guard=(mk != "CD16"), seed=seed + c)
        pos = vals > thr
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        prev = float(n_pos / max(n_pos + n_neg, 1))
        y_bin[rows_c, c] = pos.astype(np.float32)
        m_bin[rows_c, c] = True
        pos_w[c] = float(np.clip(n_neg / max(n_pos, 1), 1.0, float(pos_w_cap)))
        meta[nm] = dict(marker=mk, threshold=float(thr), n_pos=n_pos, n_neg=n_neg, prev=prev, pos_weight=float(pos_w[c]))
    return y_bin, m_bin, pos_w, reg_cols, meta


def _ifc_5lin_matrix(ifc_y, nm, thr_meta):
    pos = {mk: (ifc_y[:, nm.index(mk)] > float(thr_meta[mk])) for mk in ("CD3", "CD19", "CD56", "CD14", "CD15", "Siglec8")}
    return np.stack([
        pos["CD3"] & ~pos["CD19"] & ~pos["CD14"] & ~pos["CD15"],
        pos["CD19"] & ~pos["CD3"] & ~pos["CD14"] & ~pos["CD15"],
        pos["CD56"] & ~pos["CD3"] & ~pos["CD19"] & ~pos["CD14"] & ~pos["CD15"],
        pos["CD14"] & ~pos["CD3"] & ~pos["CD19"] & ~pos["CD15"],
        pos["CD15"] & ~pos["Siglec8"] & ~pos["CD14"] & ~pos["CD3"] & ~pos["CD19"],
    ], axis=1)


def compute_ifc_lineage_labels(ifc_y, ifc_names, ifc_tr, seed=0):
    """Derive mutually exclusive 5-lineage labels {0:T, 1:B, 2:NK, 3:Mono, 4:Neutro, -1:other} on S-BIAD452."""
    N = len(ifc_y)
    nm = [str(x) for x in ifc_names]
    meta = {}
    for i, mk in enumerate(("CD3", "CD19", "CD56", "CD14", "CD15", "Siglec8")):
        j = nm.index(mk)
        v = ifc_y[ifc_tr, j].astype(np.float64)
        meta[mk] = gmm_valley_threshold(v, apply_mad_guard=(mk in ("CD19", "CD56", "Siglec8")), seed=seed + 100 + i)

    c_mat = _ifc_5lin_matrix(ifc_y, nm, meta)
    y_cls5 = np.full(N, -1, dtype=np.int64)
    in_tr = np.zeros(N, dtype=bool)
    in_tr[ifc_tr] = True
    clean = in_tr & (c_mat.sum(1) == 1)
    y_cls5[clean] = np.argmax(c_mat[clean], axis=1)

    cnt = np.bincount(y_cls5[clean], minlength=5).astype(np.float32)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = (w / w[cnt > 0].mean()).astype(np.float32)
    meta["counts"] = [int(x) for x in cnt]
    return y_cls5, w, meta


def apply_ifc_lineage_labels(ifc_y, ifc_names, rows, thr_meta):
    """Apply frozen training thresholds from `thr_meta` onto arbitrary `rows` without fitting on eval data."""
    nm = [str(x) for x in ifc_names]
    c_mat = _ifc_5lin_matrix(ifc_y, nm, thr_meta)
    y_cls5 = np.full(len(ifc_y), -1, dtype=np.int64)
    in_rows = np.zeros(len(ifc_y), dtype=bool)
    in_rows[rows] = True
    clean = in_rows & (c_mat.sum(1) == 1)
    y_cls5[clean] = np.argmax(c_mat[clean], axis=1)
    return y_cls5


def masked_focal_bce(logits, y_bin, m_bin, pos_weight, gamma=1.5):
    """Per-lineage masked class-balanced binary focal loss averaged across active lineages."""
    m = m_bin.to(dtype=logits.dtype)
    yb = y_bin.to(dtype=logits.dtype)
    pw = pos_weight.to(device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
    pt = torch.where(yb > 0.5, torch.sigmoid(logits), 1.0 - torch.sigmoid(logits))
    mod = (1.0 - pt).clamp_min(0.0).pow(gamma)
    cw = torch.where(yb > 0.5, pw[None, :], torch.ones_like(yb))
    loss_el = bce * mod * cw * m
    cnt = m.sum(0)
    active = cnt > 0
    if not active.any():
        return logits.sum() * 0.0
    per_c = loss_el.sum(0) / cnt.clamp_min(1.0)
    return per_c[active].mean()


def within_slide_pairwise_auc_loss(scores, y_bin, m_bin, tau=1.0):
    """Soft pairwise margin ranking loss within each single-antibody slide (0% slide-offset leakage)."""
    losses = []
    for c in range(scores.shape[1]):
        mc = m_bin[:, c]
        if not mc.any():
            continue
        yc = y_bin[:, c] > 0.5
        sp = scores[mc & yc, c]
        sn = scores[mc & (~yc), c]
        if len(sp) == 0 or len(sn) == 0:
            continue
        diff = (sp[:, None] - sn[None, :]) / tau
        losses.append(F.softplus(-diff).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def ext_lineage_ce(logits_6, y_cls5, class_weights=None):
    """5-way mutually exclusive lineage CE on logits_6[:, :5] over valid external cells."""
    valid = y_cls5 >= 0
    if not valid.any():
        return logits_6.sum() * 0.0
    w = class_weights.to(device=logits_6.device, dtype=logits_6.dtype) if class_weights is not None else None
    return F.cross_entropy(logits_6[valid, :5], y_cls5[valid], weight=w)


def multilabel_logit_adjusted_focal(logits_6, y_bin, m_bin, pos_weight, pi_src, tau_la=0.5, gamma=1.5):
    """Menon ICLR 2021 binary log-odds adjusted masked focal BCE so raw test logits predict Bayes balanced log-odds."""
    pi = pi_src.to(device=logits_6.device, dtype=logits_6.dtype).clamp(1e-4, 1.0 - 1e-4)
    delta = tau_la * torch.log(pi / (1.0 - pi))
    return masked_focal_bce(logits_6 + delta[None, :], y_bin, m_bin, pos_weight, gamma=gamma)


def complementary_lineage_nll(logits_7, y_bin, m_bin, pos_weight, pi_7, tau_la=0.5):
    """7-class (+Other/Eos) surrogate complementary softmax NLL with Menon prior shift (Chou et al. ICML 2020)."""
    pi = pi_7.to(device=logits_7.device, dtype=logits_7.dtype).clamp_min(1e-4)
    adj_logits = logits_7 + tau_la * torch.log(pi)[None, :]
    log_q = F.log_softmax(adj_logits, dim=-1)
    log_q6 = log_q[:, :6]
    q6 = log_q6.exp().clamp(max=1.0 - 1e-6)
    log_1mq6 = torch.log1p(-q6)
    yb = y_bin.to(dtype=logits_7.dtype)
    m = m_bin.to(dtype=logits_7.dtype)
    pw = pos_weight.to(device=logits_7.device, dtype=logits_7.dtype)
    loss_el = torch.where(yb > 0.5, -pw[None, :] * log_q6, -log_1mq6) * m
    cnt = m.sum(0)
    active = cnt > 0
    if not active.any():
        return logits_7.sum() * 0.0
    return (loss_el.sum(0) / cnt.clamp_min(1.0))[active].mean()


class ResMLPHead(nn.Module):
    """Residual 2-layer MLP head over shared latent h, zero-initialized on the nonlinear branch."""

    def __init__(self, in_dim, out_dim, hidden=512, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        return self.linear(h) + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))
