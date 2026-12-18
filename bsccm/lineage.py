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


def compute_bsccm_lineage_gates(
    Y,
    Mk,
    tr,
    names,
    seed=0,
    pos_w_cap=20.0,
    fov=None,
    consensus_fov_mask=False,
    reclaim_cd56=False,
    return_only_glob=False,
):
    """Fit binary positive/negative lineage gates STRICTLY on source-draw rows tr.

    When consensus_fov_mask=True and fov is provided, sparse lymphocyte/baso markers
    (T/CD3, B/CD19, NK/CD56, Baso/CD123) mask out FOV-spike false positives (ONLY_GLOB)
    and ambiguous gray-zone cells (pg != pw), while CD16 (Neutro) and CD14 (Mono) stay on
    global GMM gates. If reclaim_cd56=True, CD56 within-FOV positives (ONLY_WF) are
    reclaimed as NK positives while ONLY_GLOB spikes remain masked.

    Returns (y_bin [N, 6] float32, m_bin [N, 6] bool, pos_weight [6] float32, reg_cols, meta dict).
    Non-tr rows in (y_bin, m_bin) stay 0 / False so test-draw data never enters thresholds or training.
    """
    import pandas as pd

    N = len(Y)
    names_l = [str(n) for n in names]
    reg_cols = [names_l.index("single:" + mk) for mk in LINEAGE_MARKERS]
    y_bin = np.zeros((N, 6), dtype=np.float32)
    m_bin = np.zeros((N, 6), dtype=bool)
    only_glob_mask = np.zeros((N, 6), dtype=bool)
    pos_w = np.ones(6, dtype=np.float32)
    meta = {}
    for c, (nm, mk, j) in enumerate(zip(LINEAGE_NAMES, LINEAGE_MARKERS, reg_cols)):
        valid = Mk[tr, j] & np.isfinite(Y[tr, j])
        rows_c = tr[valid]
        vals = Y[rows_c, j].astype(np.float64)
        thr = gmm_valley_threshold(vals, apply_mad_guard=(mk != "CD16"), seed=seed + c)
        pg = vals > thr
        n_masked_og = 0
        n_masked_ow = 0
        reclaimed = 0
        thr_wf = None
        if consensus_fov_mask and fov is not None and mk not in ("CD16", "CD14"):
            fov_c = fov[rows_c]
            s_v = pd.Series(vals)
            cnt = s_v.groupby(fov_c).transform("count").to_numpy()
            med = s_v.groupby(fov_c).transform("median").to_numpy()
            vals_wf = np.where(cnt >= 3, vals - med, vals)
            thr_wf = gmm_valley_threshold(vals_wf, apply_mad_guard=True, seed=seed + 50 + c)
            pw = vals_wf > thr_wf
            only_glob_mask[rows_c[pg & (~pw)], c] = True
            if nm == "NK" and reclaim_cd56:
                pos_loc = pw
                keep = ~(pg & (~pw))
                n_masked_og = int((~keep).sum())
                reclaimed = int(((~pg) & pw).sum())
            else:
                pos_loc = pg & pw
                neg_loc = (~pg) & (~pw)
                keep = pos_loc | neg_loc
                n_masked_og = int((pg & (~pw)).sum())
                n_masked_ow = int(((~pg) & pw).sum())
        else:
            pos_loc = pg
            keep = np.ones(len(vals), dtype=bool)
        kept_rows = rows_c[keep]
        pos_kept = pos_loc[keep]
        n_pos = int(pos_kept.sum())
        n_neg = int((~pos_kept).sum())
        prev = float(n_pos / max(n_pos + n_neg, 1))
        y_bin[kept_rows, c] = pos_kept.astype(np.float32)
        m_bin[kept_rows, c] = True
        pos_w[c] = float(np.clip(n_neg / max(n_pos, 1), 1.0, float(pos_w_cap)))
        meta[nm] = dict(
            marker=mk,
            threshold=float(thr),
            thr_wf=None if thr_wf is None else float(thr_wf),
            n_pos=n_pos,
            n_neg=n_neg,
            n_masked_only_glob=n_masked_og,
            n_masked_only_wf=n_masked_ow,
            reclaimed_cd56=reclaimed,
            prev=prev,
            pos_weight=float(pos_w[c]),
        )
    if return_only_glob:
        return y_bin, m_bin, pos_w, reg_cols, meta, only_glob_mask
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


def within_slide_pairwise_auc_loss(scores, y_bin, m_bin, tau=1.0, hard_neg_tau=0.0):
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
        if hard_neg_tau > 0:
            w_neg = torch.softmax(sn.detach() / float(hard_neg_tau), dim=0)
            losses.append((F.softplus(-diff) * w_neg[None, :]).sum(dim=1).mean())
        else:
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


class CosineResMLPHead(nn.Module):
    """Residual feature refinement + L2-normalized cosine classifier fixing minority weight-norm shrinkage."""

    def __init__(self, in_dim, out_dim, hidden=512, dropout=0.1, scale=12.0):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, in_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.scale = float(scale)

    def forward(self, h):
        z = h + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))
        zn = F.normalize(z, dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * F.linear(zn, wn) + self.bias


class HierLymphHead(nn.Module):
    """Hierarchical coarse-to-fine cosine head: P(Lymph,Mono,Neut,Baso) x P(T,B,NK | Lymph)."""

    def __init__(self, in_dim, hidden=512, dropout=0.1, scale=12.0):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, in_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.coarse_weight = nn.Parameter(torch.empty(4, in_dim))
        self.coarse_bias = nn.Parameter(torch.zeros(4))
        self.fine_weight = nn.Parameter(torch.empty(3, in_dim))
        self.fine_bias = nn.Parameter(torch.zeros(3))
        nn.init.normal_(self.coarse_weight, std=0.02)
        nn.init.normal_(self.fine_weight, std=0.02)
        self.scale = float(scale)

    def forward_parts(self, h):
        z = h + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))
        zn = F.normalize(z, dim=-1)
        coarse_4 = self.scale * F.linear(zn, F.normalize(self.coarse_weight, dim=-1)) + self.coarse_bias
        fine_3 = self.scale * F.linear(zn, F.normalize(self.fine_weight, dim=-1)) + self.fine_bias
        log_pc = F.log_softmax(coarse_4, dim=-1)
        log_pf = F.log_softmax(fine_3, dim=-1)
        log_p6 = torch.cat([log_pc[:, 0:1] + log_pf, log_pc[:, 1:4]], dim=-1)
        lp_c = log_p6.float().clamp(-20.0, -1e-5)
        logits_6 = (lp_c - torch.log(-torch.expm1(lp_c))).to(dtype=coarse_4.dtype)
        return logits_6, coarse_4, fine_3

    def forward(self, h):
        return self.forward_parts(h)[0]


def hier_ext_loss(coarse_4, fine_3, y_bsccm, active_cols, class_weights=None):
    """Supervise HierLymphHead cleanly on external cohorts without distorting NK vs T/B priors.

    For LymphoMNIST (active_cols=(0,1)), supervises ONLY fine_3[:, :2] (T vs B inside Lymph).
    For multi-compartment cohorts (S-BIAD452, Cleanet), supervises active coarse_4 compartments
    plus 3-way fine_3 inside lymphocyte cells (y in {0, 1, 2}).
    """
    valid = y_bsccm >= 0
    if not valid.any():
        return coarse_4.sum() * 0.0
    yv = y_bsccm[valid]
    cols = tuple(int(c) for c in active_cols)
    if cols == (0, 1):
        sub = yv < 2
        if not sub.any():
            return fine_3.sum() * 0.0
        return F.cross_entropy(fine_3[valid][sub, :2], yv[sub])

    # Coarse compartment targets: {0,1,2} -> 0 (Lymph), 3 -> 1 (Mono), 4 -> 2 (Neutro), 5 -> 3 (Baso/pDC)
    lut = torch.tensor([0, 0, 0, 1, 2, 3], dtype=torch.long, device=coarse_4.device)
    yc = lut[yv]
    act_coarse = sorted({int(lut[c].item()) for c in cols})
    c_logits = coarse_4[valid][:, act_coarse]
    remap_c = torch.full((4,), -1, dtype=torch.long, device=coarse_4.device)
    for loc_i, g_i in enumerate(act_coarse):
        remap_c[g_i] = loc_i
    yc_loc = remap_c[yc]
    cw = None
    if class_weights is not None:
        # Collapse per-class weights to active coarse weights if needed, else ignore
        cw = None
    loss_c = F.cross_entropy(c_logits, yc_loc, weight=cw)

    lym_cols = [c for c in cols if c < 3]
    lym_mask = yv < 3
    if len(lym_cols) >= 2 and lym_mask.any():
        f_logits = fine_3[valid][lym_mask][:, lym_cols]
        remap_f = torch.full((3,), -1, dtype=torch.long, device=fine_3.device)
        for loc_i, g_i in enumerate(lym_cols):
            remap_f[g_i] = loc_i
        cw_f = None
        if class_weights is not None:
            cw_f = torch.stack([class_weights[cols.index(g_i)] for g_i in lym_cols]).to(device=fine_3.device, dtype=fine_3.dtype)
        loss_f = F.cross_entropy(f_logits, remap_f[yv[lym_mask]], weight=cw_f)
        return loss_c + loss_f
    return loss_c


def neg_autofl_decorr_loss(logits_6, y_bin, m_bin, af_fov, cols=(0, 1, 2)):
    """Penalize squared Pearson r between negative lymphocyte logits and FOV-mean autofluorescence."""
    losses = []
    af_fin = torch.isfinite(af_fov)
    for c in cols:
        idx = m_bin[:, c] & (y_bin[:, c] < 0.5) & af_fin
        if int(idx.sum().item()) < 8:
            continue
        lc = logits_6[idx, c].float()
        ac = af_fov[idx].float()
        lc = lc - lc.mean()
        ac = ac - ac.mean()
        denom = lc.pow(2).sum().sqrt() * ac.pow(2).sum().sqrt()
        if float(denom.detach().item()) < 1e-8:
            continue
        r = (lc * ac).sum() / (denom + 1e-8)
        losses.append(r.pow(2))
    if not losses:
        return logits_6.sum() * 0.0
    return torch.stack(losses).mean()


def compute_cleanet_lineage_labels(cl_iraw, cl_sample, cl_names, cl_tr, seed=0):
    """Derive mutually exclusive 5-lineage BSCCM labels {0:T,1:B,2:NK,3:Mono,5:Baso} strictly on cl_tr."""
    N = len(cl_iraw)
    nm = [str(x) for x in cl_names]
    samp = np.asarray(cl_sample).astype(str)
    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[cl_tr] = True
    pos_m = {mk: np.zeros(N, dtype=bool) for mk in ("CD3", "CD19", "CD56", "CD14", "CD123")}
    thr_meta = {}
    for d_idx, donor in enumerate(sorted(set(samp[tr_mask].tolist()))):
        sel = tr_mask & (samp == donor)
        thr_meta[donor] = {}
        for m_idx, mk in enumerate(("CD3", "CD19", "CD56", "CD14", "CD123")):
            j = nm.index(mk)
            av = np.arcsinh(cl_iraw[sel, j].astype(np.float64) / 5000.0)
            m0, m1 = float(np.quantile(av, 0.25)), float(np.quantile(av, 0.95))
            if len(av) >= 20 and abs(m1 - m0) > 1e-4:
                g = GaussianMixture(2, means_init=[[m0], [m1]], random_state=seed + 200 + 10 * d_idx + m_idx).fit(av[:, None])
                lo, hi = np.sort(g.means_.ravel())
                xs = np.linspace(lo, hi, 400)
                t = float(xs[np.argmin(g.score_samples(xs[:, None]))])
            else:
                t = float(np.quantile(av, 0.9))
            if mk in ("CD19", "CD56", "CD123"):
                med = float(np.median(av))
                mad = float(np.median(np.abs(av - med)))
                t = max(t, med + 2.5 * 1.4826 * mad)
            thr_meta[donor][mk] = float(t)
            pos_m[mk][sel] = av > t

    m_t = pos_m["CD3"] & ~pos_m["CD19"] & ~pos_m["CD14"]
    m_b = pos_m["CD19"] & ~pos_m["CD3"] & ~pos_m["CD14"]
    m_nk = pos_m["CD56"] & ~pos_m["CD3"] & ~pos_m["CD19"] & ~pos_m["CD14"]
    m_mo = pos_m["CD14"] & ~pos_m["CD3"] & ~pos_m["CD19"]
    m_ba = pos_m["CD123"] & ~pos_m["CD14"] & ~pos_m["CD3"] & ~pos_m["CD19"] & ~pos_m["CD56"]
    active_cols = (0, 1, 2, 3, 5)
    c_mat = np.stack([m_t, m_b, m_nk, m_mo, m_ba], axis=1)
    clean = tr_mask & (c_mat.sum(1) == 1)
    y_cls6 = np.full(N, -1, dtype=np.int64)
    loc = np.argmax(c_mat[clean], axis=1)
    y_cls6[clean] = np.asarray(active_cols, dtype=np.int64)[loc]
    cnt = np.bincount(loc, minlength=5).astype(np.float32)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = (w / w[cnt > 0].mean()).astype(np.float32)
    thr_meta["counts"] = {bs: int(c) for bs, c in zip(("T", "B", "NK", "Mono", "Baso/pDC"), cnt)}
    return y_cls6, active_cols, w, thr_meta
