"""Origin: cc (Claude Code, 2026-12-13) - N145 pairing study bag construction, sampler, and 1-D W2 + bag-mean losses.
Purpose: Support Scenarios A (1-1 unpaired within bags of size 1, 4, 16, fov, 64, 256, slide) and B1
  (different-cells unpaired across disjoint half-slide FOVs with 1:2 count imbalance), plus midpoint quantile
  1-D Wasserstein-2 helpers shared with Scenario B2 on S-BIAD452.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
import numpy as np
import torch


PAIR_BAG_SPECS = ('1', '4', '16', 'fov', '64', '256', 'slide')


@dataclass
class BagPlan:
    mode: str                 # 'bag' or 'b1_disjoint'
    bag_spec: str
    train_rows: np.ndarray    # sorted global cell IDs exposed to the image dataloader
    is_paired: bool           # fast exact MSE path when bag_spec == '1'
    is_large: bool            # True when bags > bs (subsampled per batch, matched against precomputed label quantiles)
    row_to_marker: np.ndarray # len N_all, marker index in 0..7 (-1 outside train_rows)
    row_to_bag: np.ndarray    # len N_all, local bag id (-1 outside train_rows)
    bag_marker: np.ndarray    # len n_bags, marker index in 0..7
    bag_rows: list            # list of 1D int64 arrays (image global row IDs per bag)
    bag_y_sorted: list        # list of 1D float32 arrays (only populated for is_large, else None)
    bag_y_mean: np.ndarray    # len n_bags float32 (populated for is_large)
    target_steps: int         # target batches per epoch for BatchSampler
    meta: dict


def interp_quantiles_1d(y_sorted: torch.Tensor, n_out: int) -> torch.Tensor:
    """Linearly interpolate a sorted 1D label bank to n_out midpoint quantile targets."""
    if n_out <= 0:
        return y_sorted.new_zeros((0,))
    m = y_sorted.numel()
    if m == 0:
        raise ValueError("Empty label bank in interp_quantiles_1d")
    if m == 1 or n_out == 1:
        if m == 1:
            return y_sorted.expand(n_out)
        q = torch.tensor([0.5], device=y_sorted.device, dtype=torch.float32)
    else:
        q = (torch.arange(n_out, device=y_sorted.device, dtype=torch.float32) + 0.5) / float(n_out)
    pos = (q * float(m) - 0.5).clamp(0.0, float(m - 1))
    lo = pos.floor().long().clamp(0, m - 1)
    hi = (lo + 1).clamp(0, m - 1)
    w = (pos - lo.float()).to(y_sorted.dtype)
    return (1.0 - w) * y_sorted[lo] + w * y_sorted[hi]


def build_bsccm_bags(
    tr: np.ndarray,
    Y: np.ndarray,
    Mk: np.ndarray,
    slide: np.ndarray,
    fov: np.ndarray,
    mode: str,
    bag_spec: str,
    seed: int = 0,
    bs: int = 256,
) -> BagPlan:
    """Build strictly inductive single-stain bags (Scenario A) or disjoint image/label pools (Scenario B1)."""
    if mode not in ('bag', 'b1_disjoint'):
        raise ValueError(f"Unknown pair mode {mode!r}")
    if mode == 'bag' and bag_spec not in PAIR_BAG_SPECS:
        raise ValueError(f"Unknown bag_spec {bag_spec!r}; expected one of {PAIR_BAG_SPECS}")
    if mode == 'b1_disjoint':
        bag_spec = 'slide'

    tr = np.asarray(tr, dtype=np.int64)
    n_all = len(Y)
    single_mask = Mk[tr, :8].any(axis=1)
    tr_s = np.sort(tr[single_mask])
    if len(tr_s) < bs:
        raise ValueError(f"Too few single-stain training cells ({len(tr_s)}) for batch size {bs}")
    if not (Mk[tr_s, :8].sum(axis=1) == 1).all():
        raise AssertionError("Expected strictly 1 active single marker per single-stain training cell")
    if not np.isfinite(Y[tr_s, :8][Mk[tr_s, :8]]).all():
        raise ValueError("Non-finite target values in single-stain training cells")

    marker_of_s = np.argmax(Mk[tr_s, :8], axis=1).astype(np.int64)
    slide_s = np.asarray(slide[tr_s], dtype=np.int64)
    fov_s = np.asarray(fov[tr_s], dtype=np.int64)
    total_single = len(tr_s)

    row_to_marker = np.full(n_all, -1, dtype=np.int64)
    row_to_bag = np.full(n_all, -1, dtype=np.int64)

    if mode == 'bag' and bag_spec == '1':
        row_to_marker[tr_s] = marker_of_s
        meta = dict(
            mode=mode,
            bag_spec='1',
            n_single_train=int(total_single),
            n_img_rows=int(total_single),
            n_lbl_rows=int(total_single),
            n_bags=int(total_single),
            bag_size_min=1,
            bag_size_median=1.0,
            bag_size_max=1,
            sha256=hashlib.sha256(tr_s.tobytes()).hexdigest(),
        )
        return BagPlan(
            mode=mode, bag_spec='1', train_rows=tr_s, is_paired=True, is_large=False,
            row_to_marker=row_to_marker, row_to_bag=row_to_bag,
            bag_marker=marker_of_s, bag_rows=[], bag_y_sorted=[],
            bag_y_mean=np.zeros((0,), dtype=np.float32),
            target_steps=max(1, total_single // bs), meta=meta,
        )

    bag_rows = []
    bag_marker = []
    bag_y_sorted = []
    bag_y_mean = []
    lbl_total = 0

    pairs = sorted({(int(s), int(m)) for s, m in zip(slide_s, marker_of_s)})
    rng = np.random.default_rng(int(seed) + (14500 if mode == 'bag' else 14510))

    for sl_id, mk_id in pairs:
        sel = np.flatnonzero((slide_s == sl_id) & (marker_of_s == mk_id))
        rows_sm = tr_s[sel]
        fovs_sm = fov_s[sel]
        if mode == 'bag':
            if bag_spec == 'fov':
                u_fovs, inv = np.unique(fovs_sm, return_inverse=True)
                for fi in range(len(u_fovs)):
                    br = rows_sm[inv == fi]
                    bag_rows.append(np.sort(br))
                    bag_marker.append(mk_id)
                lbl_total += len(rows_sm)
            elif bag_spec == 'slide':
                br = np.sort(rows_sm)
                bag_rows.append(br)
                bag_marker.append(mk_id)
                yv = np.sort(Y[br, mk_id].astype(np.float32))
                bag_y_sorted.append(yv)
                bag_y_mean.append(float(yv.mean()))
                lbl_total += len(br)
            else:
                bsize = int(bag_spec)
                if bsize > bs:
                    raise ValueError(f"Medium bag size {bsize} exceeds batch size {bs}")
                perm = rng.permutation(rows_sm)
                min_tail = max(2, bsize // 4)
                for st in range(0, len(perm), bsize):
                    chunk = perm[st:st + bsize]
                    if len(chunk) < min_tail and st > 0:
                        continue
                    bag_rows.append(np.sort(chunk))
                    bag_marker.append(mk_id)
                    lbl_total += len(chunk)
        else:
            # Scenario B1: split FOVs 50/50 -> Half 1 (50% of cells = ~25% of slide) images,
            # Half 2 (100% of cells = ~50% of slide) labels. Zero cell & zero FOV overlap, 1:2 count ratio.
            u_fovs = rng.permutation(np.unique(fovs_sm))
            if len(u_fovs) < 2:
                raise ValueError(f"Slide {sl_id} marker {mk_id} has < 2 FOVs for B1 disjoint split")
            half = len(u_fovs) // 2
            fov_img = u_fovs[:half]
            fov_lbl = u_fovs[half:]
            raw_img = rows_sm[np.isin(fovs_sm, fov_img)]
            lbl_rows = np.sort(rows_sm[np.isin(fovs_sm, fov_lbl)])
            n_keep = max(1, len(raw_img) // 2)
            img_rows = np.sort(rng.choice(raw_img, size=n_keep, replace=False))
            if np.intersect1d(img_rows, lbl_rows).size > 0:
                raise AssertionError("B1 cell overlap detected")
            if np.intersect1d(fov[img_rows], fov[lbl_rows]).size > 0:
                raise AssertionError("B1 FOV overlap detected")
            bag_rows.append(img_rows)
            bag_marker.append(mk_id)
            # Only lbl_rows labels enter y_sorted / y_mean; img_rows labels are NEVER read.
            yv = np.sort(Y[lbl_rows, mk_id].astype(np.float32))
            bag_y_sorted.append(yv)
            bag_y_mean.append(float(yv.mean()))
            lbl_total += len(lbl_rows)

    is_large = (mode == 'b1_disjoint') or (bag_spec == 'slide')
    train_rows = np.sort(np.concatenate(bag_rows))
    if len(np.unique(train_rows)) != len(train_rows):
        raise AssertionError("Duplicate training row assigned across bags")
    for b_id, (br, mk_id) in enumerate(zip(bag_rows, bag_marker)):
        row_to_bag[br] = b_id
        row_to_marker[br] = mk_id

    sizes = np.array([len(br) for br in bag_rows], dtype=np.int64)
    bag_marker_arr = np.asarray(bag_marker, dtype=np.int64)
    bag_y_mean_arr = np.asarray(bag_y_mean, dtype=np.float32) if is_large else np.zeros((0,), dtype=np.float32)

    h = hashlib.sha256()
    h.update(train_rows.tobytes())
    h.update(sizes.tobytes())
    if is_large:
        for yv in bag_y_sorted:
            h.update(yv.tobytes())

    meta = dict(
        mode=mode,
        bag_spec=bag_spec,
        n_single_train=int(total_single),
        n_img_rows=int(len(train_rows)),
        n_lbl_rows=int(lbl_total),
        n_bags=int(len(bag_rows)),
        is_large=bool(is_large),
        bag_size_min=int(sizes.min()),
        bag_size_median=float(np.median(sizes)),
        bag_size_max=int(sizes.max()),
        sha256=h.hexdigest(),
    )
    target_steps = max(len(bag_rows), total_single // bs) if is_large else max(1, len(train_rows) // bs)
    return BagPlan(
        mode=mode, bag_spec=bag_spec, train_rows=train_rows, is_paired=False, is_large=is_large,
        row_to_marker=row_to_marker, row_to_bag=row_to_bag,
        bag_marker=bag_marker_arr, bag_rows=bag_rows,
        bag_y_sorted=bag_y_sorted, bag_y_mean=bag_y_mean_arr,
        target_steps=target_steps, meta=meta,
    )


class BagBatchSampler:
    """Yield batches of local dataset indices aligned with BagPlan.train_rows."""

    def __init__(self, plan: BagPlan, bs: int = 256, seed: int = 0):
        self.plan = plan
        self.bs = int(bs)
        self.seed = int(seed)
        self.epoch = 0
        self.local_bag_rows = [
            np.searchsorted(plan.train_rows, br).astype(np.int64) for br in plan.bag_rows
        ] if not plan.is_paired else []
        if plan.is_paired or plan.is_large:
            self.fixed_len = plan.target_steps
        else:
            self.fixed_len = max(1, len(self._raw_batches(epoch=0)))

    def _raw_batches(self, epoch: int):
        rng = np.random.default_rng(self.seed + 14520 + int(epoch))
        if self.plan.is_paired:
            perm = rng.permutation(len(self.plan.train_rows))
            return [perm[i:i + self.bs].tolist() for i in range(0, len(perm) - self.bs + 1, self.bs)]

        if self.plan.is_large:
            n_bags = len(self.local_bag_rows)
            n_steps = self.fixed_len
            batches = []
            bag_cycle = []
            while len(bag_cycle) < n_steps:
                bag_cycle.extend(rng.permutation(n_bags).tolist())
            bag_cycle = bag_cycle[:n_steps]
            for b_id in bag_cycle:
                rows = self.local_bag_rows[b_id]
                replace = len(rows) < self.bs
                pick = rng.choice(rows, size=self.bs, replace=replace)
                batches.append(pick.tolist())
            return batches

        order = rng.permutation(len(self.local_bag_rows))
        batches = []
        cur = []
        for b_id in order:
            br = self.local_bag_rows[b_id]
            if cur and len(cur) + len(br) > self.bs:
                batches.append(cur)
                cur = []
            cur.extend(br.tolist())
        if len(cur) >= max(32, self.bs // 2):
            batches.append(cur)
        elif not batches and cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        batches = self._raw_batches(self.epoch)
        if not self.plan.is_paired and not self.plan.is_large:
            if len(batches) > self.fixed_len:
                batches = batches[:self.fixed_len]
            elif len(batches) < self.fixed_len:
                rng = np.random.default_rng(self.seed + 14599 + int(self.epoch))
                extra = rng.choice(len(batches), size=self.fixed_len - len(batches), replace=True)
                batches = batches + [batches[int(i)] for i in extra]
        yield from batches

    def __len__(self):
        return self.fixed_len


def prepare_pairing_tensors(plan: BagPlan, device: str) -> dict:
    """Move lookup tables and large-bag quantile banks to device."""
    out = dict(
        row_marker=torch.as_tensor(plan.row_to_marker, dtype=torch.long, device=device),
        row_bag=torch.as_tensor(plan.row_to_bag, dtype=torch.long, device=device),
        bag_marker=torch.as_tensor(plan.bag_marker, dtype=torch.long, device=device),
    )
    if plan.is_large:
        out['bag_y_sorted'] = [torch.as_tensor(y, dtype=torch.float32, device=device) for y in plan.bag_y_sorted]
        out['bag_y_mean'] = torch.as_tensor(plan.bag_y_mean, dtype=torch.float32, device=device)
    return out


def bag_ot_loss(
    pred: torch.Tensor,
    g: torch.Tensor,
    y: torch.Tensor,
    plan: BagPlan,
    tensors: dict,
    bag_mean_w: float = 0.5,
) -> torch.Tensor:
    """Compute per-marker balanced bag-mean MSE + 1-D W2 sorted MSE."""
    pred = pred.float()
    y = y.float()
    if plan.is_paired:
        mk = tensors['row_marker'][g]
        idx = torch.arange(len(g), device=pred.device)
        sq = (pred[idx, mk] - y[idx, mk]).square()
        per_mk = []
        for m_id in range(8):
            sel = mk == m_id
            if sel.any():
                per_mk.append(sq[sel].mean())
        return torch.stack(per_mk).mean() if per_mk else pred.sum() * 0.0

    b_ids = tensors['row_bag'][g]
    uniq_bags, inv = torch.unique(b_ids, sorted=True, return_inverse=True)
    losses_per_mk = [[] for _ in range(8)]
    ot_w = 1.0 - float(bag_mean_w)

    if plan.is_large:
        y_sorted_list = tensors['bag_y_sorted']
        y_mean_all = tensors['bag_y_mean']
        for local_i, b_id_t in enumerate(uniq_bags):
            b_id = int(b_id_t.item())
            mk_id = int(plan.bag_marker[b_id])
            sel = inv == local_i
            p_b = pred[sel, mk_id]
            p_s = torch.sort(p_b).values
            y_q = interp_quantiles_1d(y_sorted_list[b_id], len(p_s))
            l_mean = (p_b.mean() - y_mean_all[b_id]).square()
            l_ot = (p_s - y_q).square().mean()
            losses_per_mk[mk_id].append(bag_mean_w * l_mean + ot_w * l_ot)
    else:
        for local_i, b_id_t in enumerate(uniq_bags):
            b_id = int(b_id_t.item())
            mk_id = int(plan.bag_marker[b_id])
            sel = inv == local_i
            p_b = pred[sel, mk_id]
            y_b = y[sel, mk_id]
            l_mean = (p_b.mean() - y_b.mean()).square()
            l_ot = (torch.sort(p_b).values - torch.sort(y_b).values).square().mean()
            losses_per_mk[mk_id].append(bag_mean_w * l_mean + ot_w * l_ot)

    mk_means = [torch.stack(ls).mean() for ls in losses_per_mk if ls]
    return torch.stack(mk_means).mean() if mk_means else pred.sum() * 0.0
