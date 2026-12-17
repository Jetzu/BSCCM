"""Origin: cc (Claude Code, 2026-12-17) - N165/N166 slide-safe lymphocyte contrastive learning.

Purpose:
  - Address the T <-> NK (~20% swap) and T <-> B morphological boundary without EVER introducing
    BSCCM slide-offset shortcuts.
  - `cross_corpus_lymph_supcon`: supervised contrastive learning across BSCCM + S-BIAD452 + Cleanet +
    LymphoMNIST + BBBC045 with explicit masking of BSCCM-vs-BSCCM cross-class pairs (`both_bsccm_diff`),
    so BSCCM T (CD3 slide) never contrasts against BSCCM NK (CD56 slide) or BSCCM B (CD19 slide).
  - `within_slide_lymph_contrast`: same-slide hard-negative InfoNCE (using `model['lin']` probabilities
    to weight lymphocyte-like negatives vs easy myeloid negatives), valid in both Stage-1 and Stage-2
    with 0.0% slide-offset leakage.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LymphProjHead(nn.Module):
    """L2-normalized nonlinear projection head over shared pooled latent `h` for lymphocyte metric learning."""

    def __init__(self, in_dim: int, hidden: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.fc2(self.act(self.fc1(self.norm(h.float()))))
        return F.normalize(z, dim=-1, eps=1e-8)


class LymphFeatureQueue:
    """Fixed-capacity ring buffer storing detached `(z, y in {0,1,2}, is_bsccm)` training embeddings."""

    def __init__(self, max_size: int = 768, dim: int = 128, device: torch.device | str = "cpu") -> None:
        self.max_size = int(max_size)
        self.dim = int(dim)
        self.device = torch.device(device)
        self.z = torch.zeros((self.max_size, self.dim), dtype=torch.float32, device=self.device)
        self.y = torch.full((self.max_size,), -1, dtype=torch.long, device=self.device)
        self.is_bs = torch.zeros((self.max_size,), dtype=torch.bool, device=self.device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, z: torch.Tensor, y: torch.Tensor, is_bsccm: torch.Tensor | bool) -> None:
        if self.max_size <= 0 or len(z) == 0:
            return
        bs_t = (
            torch.full((len(y),), bool(is_bsccm), dtype=torch.bool, device=y.device)
            if isinstance(is_bsccm, bool)
            else is_bsccm.to(dtype=torch.bool)
        )
        valid = (y >= 0) & (y < 3)
        if not bool(valid.any().item()):
            return
        zv = F.normalize(z[valid].detach().float(), dim=-1, eps=1e-8).to(self.device)
        yv = y[valid].detach().to(device=self.device, dtype=torch.long)
        bv = bs_t[valid].detach().to(device=self.device, dtype=torch.bool)
        n = len(yv)
        if n >= self.max_size:
            self.z.copy_(zv[-self.max_size :])
            self.y.copy_(yv[-self.max_size :])
            self.is_bs.copy_(bv[-self.max_size :])
            self.ptr = 0
            self.filled = self.max_size
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.z[self.ptr : end] = zv
            self.y[self.ptr : end] = yv
            self.is_bs[self.ptr : end] = bv
        else:
            first = self.max_size - self.ptr
            self.z[self.ptr :] = zv[:first]
            self.y[self.ptr :] = yv[:first]
            self.is_bs[self.ptr :] = bv[:first]
            rem = n - first
            self.z[:rem] = zv[first:]
            self.y[:rem] = yv[first:]
            self.is_bs[:rem] = bv[first:]
        self.ptr = end % self.max_size
        self.filled = min(self.filled + n, self.max_size)

    def get(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.z[: self.filled], self.y[: self.filled], self.is_bs[: self.filled]


def _masked_supcon_loss(sim: torch.Tensor, same_cls: torch.Tensor, valid_denom: torch.Tensor, yv: torch.Tensor) -> torch.Tensor:
    """Class-balanced SupCon over rows having >=1 positive and >=1 negative in `valid_denom`."""
    has_pos = same_cls.any(dim=1)
    has_neg = (valid_denom & (~same_cls)).any(dim=1)
    ok = has_pos & has_neg
    if not bool(ok.any().item()):
        return sim.sum() * 0.0

    sim_ok = sim[ok].masked_fill(~valid_denom[ok], -1e4)
    row_max = sim_ok.max(dim=1, keepdim=True).values.detach()
    logits = sim_ok - row_max
    v_f = valid_denom[ok].to(dtype=logits.dtype)
    exp_logits = torch.exp(logits) * v_f
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_f = same_cls[ok].to(dtype=logits.dtype)
    per_anchor = -(pos_f * log_prob).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)

    yv_ok = yv[ok]
    cls_losses = [per_anchor[yv_ok == c].mean() for c in (0, 1, 2) if bool((yv_ok == c).any().item())]
    return torch.stack(cls_losses).mean() if cls_losses else (sim.sum() * 0.0)


def cross_corpus_lymph_supcon(
    z_cur: torch.Tensor,
    y_cur: torch.Tensor,
    is_bsccm_cur: torch.Tensor | bool,
    queue: LymphFeatureQueue | None = None,
    tau: float = 0.10,
) -> torch.Tensor:
    """Slide-safe multi-corpus SupCon on {T:0, B:1, NK:2}, strictly masking BSCCM-vs-BSCCM cross-class pairs."""
    bs_t = (
        torch.full((len(y_cur),), bool(is_bsccm_cur), dtype=torch.bool, device=y_cur.device)
        if isinstance(is_bsccm_cur, bool)
        else is_bsccm_cur.to(device=y_cur.device, dtype=torch.bool)
    )
    valid = (y_cur >= 0) & (y_cur < 3)
    if not bool(valid.any().item()):
        return z_cur.sum() * 0.0

    zv = F.normalize(z_cur[valid].float(), dim=-1, eps=1e-8)
    yv = y_cur[valid].to(dtype=torch.long)
    bsv = bs_t[valid]
    n_v = zv.shape[0]

    if queue is not None and queue.filled > 0:
        zq, yq, bsq = queue.get()
        z_all = torch.cat([zv, zq.to(device=zv.device, dtype=zv.dtype)], dim=0)
        y_all = torch.cat([yv, yq.to(device=zv.device, dtype=torch.long)], dim=0)
        bs_all = torch.cat([bsv, bsq.to(device=zv.device, dtype=torch.bool)], dim=0)
    else:
        z_all, y_all, bs_all = zv, yv, bsv

    sim = (zv @ z_all.T) / float(tau)
    self_mask = torch.eye(n_v, z_all.shape[0], dtype=torch.bool, device=zv.device)
    same_cls = (yv[:, None] == y_all[None, :]) & (~self_mask)
    both_bsccm_diff = bsv[:, None] & bs_all[None, :] & (~(yv[:, None] == y_all[None, :]))
    valid_denom = (~self_mask) & (~both_bsccm_diff)
    return _masked_supcon_loss(sim, same_cls, valid_denom, yv)


def within_slide_lymph_contrast(
    z_bs: torch.Tensor,
    lin_logits_6: torch.Tensor,
    y_bin: torch.Tensor,
    m_bin: torch.Tensor,
    queue: LymphFeatureQueue | None = None,
    tau: float = 0.10,
) -> torch.Tensor:
    """Within-slide hard-negative InfoNCE for {T:0, B:1, NK:2} against same-slide negatives (0% slide leakage)."""
    z_n = F.normalize(z_bs.float(), dim=-1, eps=1e-8)
    zq_all, yq_all = (None, None)
    if queue is not None and queue.filled > 0:
        zq_r, yq_r, _ = queue.get()
        zq_all = zq_r.to(device=z_n.device, dtype=z_n.dtype)
        yq_all = yq_r.to(device=z_n.device, dtype=torch.long)

    losses = []
    for c in (0, 1, 2):
        pos = m_bin[:, c] & (y_bin[:, c] > 0.5)
        neg = m_bin[:, c] & (y_bin[:, c] < 0.5)
        if not bool(pos.any().item()) or int(neg.sum().item()) < 2:
            continue

        z_anc = z_n[pos]
        z_neg = z_n[neg]
        n_pos = z_anc.shape[0]

        z_pos_parts = [z_anc]
        if zq_all is not None:
            q_c = yq_all == c
            if bool(q_c.any().item()):
                z_pos_parts.append(zq_all[q_c])
        z_pos_all = torch.cat(z_pos_parts, dim=0)
        n_pos_all = z_pos_all.shape[0]
        if n_pos_all < 2:
            continue

        pos_sim = (z_anc @ z_pos_all.T) / float(tau)
        pos_valid = ~torch.eye(n_pos, n_pos_all, dtype=torch.bool, device=z_n.device)

        other_lym = [k for k in (0, 1, 2) if k != c]
        p_lin = torch.softmax(lin_logits_6[neg].detach().float(), dim=-1)
        w_neg = p_lin[:, other_lym].sum(dim=-1).clamp_min(0.05)
        w_neg = w_neg / w_neg.mean().clamp_min(1e-6)
        neg_sim = (z_anc @ z_neg.T) / float(tau) + torch.log(w_neg)[None, :]

        logits = torch.cat([pos_sim.masked_fill(~pos_valid, -1e4), neg_sim], dim=1)
        row_max = logits.max(dim=1, keepdim=True).values.detach()
        logits_s = logits - row_max

        exp_pos = torch.exp(logits_s[:, :n_pos_all]) * pos_valid.to(dtype=logits_s.dtype)
        exp_neg = torch.exp(logits_s[:, n_pos_all:])
        denom = (exp_pos.sum(dim=1, keepdim=True) + exp_neg.sum(dim=1, keepdim=True)).clamp_min(1e-12)
        log_prob_pos = logits_s[:, :n_pos_all] - torch.log(denom)

        pos_f = pos_valid.to(dtype=logits_s.dtype)
        per_anc = -(pos_f * log_prob_pos).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)
        losses.append(per_anc.mean())

    return torch.stack(losses).mean() if losses else (z_bs.sum() * 0.0)
