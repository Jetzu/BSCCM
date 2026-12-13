#!/usr/bin/env python3
"""Origin: cc (Claude Code, 2026-12-13) - N145 Scenario B2: S-BIAD452 LODO cross-aliquot unpaired distribution matching.
Purpose: Evaluate leave-one-donor-out (3 donors) marker correlation and 6-lineage classification when training
  images (subset A) and fluorescence labels (subset B) come from DISJOINT cells, across Dirichlet-reweighted
  composition-varied pseudo-samples K in {1, 4, 16, 64}, paired LODO control, and optional 1%/5% paired anchors.
  Lineage gating for Dirichlet resampling is fit strictly on training donors (never the held-out test donor).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from contextlib import nullcontext

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, average_precision_score

from bsccm.n133_portfolio import ModelEMA
from bsccm.pairing import interp_quantiles_1d

sys.path.insert(0, str(glob.glob(ROOT + "/.agent-research/results/N087-*")[0] + "/codex"))
import n087_sandbox_eval as SE

MARKERS = ['CD15', 'Siglec8', 'CD14', 'CD19', 'CD3', 'CD45', 'CD4', 'CD56', 'CD8']
MI = {m: i for i, m in enumerate(MARKERS)}
LIN6_NAMES = ['T', 'B', 'NK', 'Mono', 'Neutro', 'Other']
VERSION = 1


def donor_ids(samples):
    out = []
    for s in samples:
        m = re.fullmatch(r'sample([012])(?:_(?:early|late))?', str(s))
        if m is None:
            raise ValueError(f'Unrecognised sample {s!r}')
        out.append(int(m[1]))
    return np.asarray(out)


def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return None
    a, b = a - a.mean(), b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / d, -1.0, 1.0)) if d > 1e-12 else None


def map_gate_to_6lin(types):
    """Map S-BIAD452 hierarchical gate labels to 6 mutually exclusive classes: T, B, NK, Mono, Neutro, Other."""
    out = np.full(len(types), 5, dtype=np.int64)  # default Other (eos, lym_other, other)
    out[np.isin(types, ('T4', 'T8', 'Tother'))] = 0
    out[types == 'B'] = 1
    out[types == 'NK'] = 2
    out[types == 'mono'] = 3
    out[types == 'neut'] = 4
    return out


def _split_donor_pools(tr: np.ndarray, donor: np.ndarray, anchor_frac: float = 0.0, seed: int = 0):
    """Deterministically carve out optional paired anchor rows, then split remaining training cells 50/50
    into disjoint Subset A (images only) and Subset B (labels only) per training donor."""
    rng = np.random.default_rng(int(seed) + 14550)
    tr = np.sort(np.asarray(tr, dtype=np.int64))
    train_donors = sorted(np.unique(donor[tr]).tolist())
    donor_pools = []
    anc_all, img_all, lbl_all = [], [], []
    for d_id in train_donors:
        sel_d = np.flatnonzero(donor[tr] == d_id)
        perm_d = rng.permutation(len(sel_d))
        n_anc = int(round(anchor_frac * len(perm_d)))
        anc_rows = np.sort(tr[sel_d[perm_d[:n_anc]]]) if n_anc > 0 else np.zeros((0,), dtype=np.int64)
        rem = perm_d[n_anc:]
        half = len(rem) // 2
        a_rows = np.sort(tr[sel_d[rem[:half]]])
        b_rows = np.sort(tr[sel_d[rem[half:]]])
        if np.intersect1d(a_rows, b_rows).size > 0:
            raise AssertionError("B2 subset A and B overlap")
        donor_pools.append((int(d_id), anc_rows, a_rows, b_rows))
        if len(anc_rows):
            anc_all.append(anc_rows)
        img_all.append(a_rows)
        lbl_all.append(b_rows)
    anchor_arr = np.sort(np.concatenate(anc_all)) if anc_all else np.zeros((0,), dtype=np.int64)
    img_pool = np.sort(np.concatenate(img_all))
    lbl_pool = np.sort(np.concatenate(lbl_all))
    if np.intersect1d(img_pool, lbl_pool).size > 0:
        raise AssertionError("B2 global image & label subsets overlap")
    if len(anchor_arr) > 0 and (np.intersect1d(anchor_arr, img_pool).size > 0 or np.intersect1d(anchor_arr, lbl_pool).size > 0):
        raise AssertionError("B2 anchor overlaps A/B")
    return donor_pools, anchor_arr, img_pool, lbl_pool


def build_b2_donor_bags(
    tr: np.ndarray,
    raw: np.ndarray,
    y: np.ndarray,
    donor: np.ndarray,
    k_samples: int,
    alpha: float = 0.5,
    anchor_frac: float = 0.0,
    seed: int = 0,
    bs: int = 256,
    pools=None,
):
    """For each training donor's disjoint Subset A (images) and Subset B (labels), build K pseudo-samples of
    unequal 1:2 sizes (4000 imgs from A, 8000 labels from B) using simulator-oracle Dirichlet(alpha) weights over
    the 6 hierarchical lineage classes gated strictly on training donors (zero test-donor access).
    """
    if pools is None:
        donor_pools, anchor_arr, img_all, lbl_all = _split_donor_pools(tr, donor, anchor_frac=anchor_frac, seed=seed)
    else:
        donor_pools, anchor_arr, img_all, lbl_all = pools
    rng = np.random.default_rng(int(seed) + 14551)

    bags = []
    n_img_per_bag = 4000
    n_lbl_per_bag = 8000

    for d_id, _anc_rows, a_rows, b_rows in donor_pools:
        # Simulator-oracle aliquot composer: gate strictly on this training donor's disjoint pools
        a_lin = map_gate_to_6lin(SE.gate(raw[a_rows].astype(np.float64)))
        b_lin = map_gate_to_6lin(SE.gate(raw[b_rows].astype(np.float64)))

        active_cls = [c for c in range(6) if (a_lin == c).sum() >= 5 and (b_lin == c).sum() >= 5]
        a_by_c = {c: a_rows[a_lin == c] for c in active_cls}
        b_by_c = {c: b_rows[b_lin == c] for c in active_cls}
        base_prop = np.array([(b_lin == c).sum() for c in active_cls], dtype=np.float64)
        base_prop = base_prop / base_prop.sum()

        for k_idx in range(k_samples):
            if k_samples == 1:
                weights = base_prop
            else:
                conc = np.maximum(alpha, 0.05) * (len(active_cls) * base_prop)
                conc = np.clip(conc, 0.15, None)
                weights = rng.dirichlet(conc)
            n_img_c = rng.multinomial(n_img_per_bag, weights)
            n_lbl_c = rng.multinomial(n_lbl_per_bag, weights)
            bag_img = np.concatenate([
                rng.choice(a_by_c[c], size=int(nc), replace=True)
                for c, nc in zip(active_cls, n_img_c) if nc > 0
            ])
            bag_lbl = np.concatenate([
                rng.choice(b_by_c[c], size=int(nc), replace=True)
                for c, nc in zip(active_cls, n_lbl_c) if nc > 0
            ])
            bag_img = rng.permutation(bag_img).astype(np.int64)
            y_b = y[bag_lbl].astype(np.float32)
            y_sorted = np.sort(y_b, axis=0)
            y_mean = y_b.mean(axis=0).astype(np.float32)
            bags.append(dict(
                donor=int(d_id),
                k_idx=int(k_idx),
                img_rows=bag_img,
                y_sorted=y_sorted,
                y_mean=y_mean,
                weights=weights.tolist(),
            ))

    return dict(
        bags=bags,
        anchor_rows=anchor_arr,
        img_pool=img_all,
        lbl_pool=lbl_all,
        train_donors=[d for d, *_ in donor_pools],
        n_batches_per_epoch=max(len(bags), len(img_all) // bs),
    )


class Cells(torch.utils.data.Dataset):
    def __init__(self, path, rows):
        self.path, self.rows = str(path), np.asarray(rows)
        self.images = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode='r')
        r = int(self.rows[i])
        return torch.from_numpy(np.array(self.images[r], dtype=np.float32)), r


def augment(x):
    n, _, h, w = x.shape
    k = torch.randint(4, (n,), device=x.device)
    out = torch.empty_like(x)
    for rot in range(4):
        sel = k == rot
        if sel.any():
            out[sel] = torch.rot90(x[sel], rot, (-2, -1))
    flip = torch.rand(n, device=x.device) < 0.5
    if flip.any():
        out[flip] = out[flip].flip(-1)
    shifts = torch.randint(-4, 5, (n, 2), device=x.device)
    yy = torch.arange(h, device=x.device)[None, :, None] - shifts[:, 0, None, None]
    xx = torch.arange(w, device=x.device)[None, None, :] - shifts[:, 1, None, None]
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    shifted = out.permute(0, 2, 3, 1)[torch.arange(n, device=x.device)[:, None, None],
                                        yy.clamp(0, h - 1), xx.clamp(0, w - 1)]
    return (shifted * valid[..., None]).permute(0, 3, 1, 2).contiguous()


def build_model(arch='convnext_base', drop_path=0.3, tiny=False):
    import timm
    if tiny:
        enc = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        nf = 8
    else:
        kw = {'drop_path_rate': drop_path} if drop_path > 0 else {}
        enc = timm.create_model(arch, pretrained=False, in_chans=3, num_classes=0, **kw)
        nf = enc.num_features
    head = nn.Linear(nf, 9)
    return nn.ModuleDict({'enc': enc, 'head': head})


def eval_test_donor(model, lf_path, te, scale, y, raw, bs, device, workers):
    model.eval()
    dl = torch.utils.data.DataLoader(Cells(lf_path, te), batch_size=bs, shuffle=False, num_workers=workers, pin_memory=device == 'cuda')
    preds, rows = [], []
    with torch.no_grad():
        for x, r in dl:
            bx = x.to(device) / scale
            with torch.autocast(device, torch.bfloat16, enabled=device == 'cuda'):
                h = model['enc'](bx)
            preds.append(model['head'](h.float()).cpu().numpy())
            rows.append(r.numpy())
    P = np.concatenate(preds, axis=0)
    G = np.concatenate(rows, axis=0)
    Yt = y[G]
    per_r = {m: pearson(P[:, j], Yt[:, j]) for j, m in enumerate(MARKERS)}
    macro_r = float(np.mean([v for v in per_r.values() if v is not None]))

    # 5-lineage confusion matrix on held-out donor hierarchical gates (as N097 sandbox: T, B, NK, Mono, Neutro)
    types_te = SE.gate(raw[G].astype(np.float64))
    y_lin = map_gate_to_6lin(types_te)  # 0..4 = T, B, NK, Mono, Neutro; 5 = Other
    LIN5_COLS = [MI[m] for m in ('CD3', 'CD19', 'CD56', 'CD14', 'CD15')]
    p5 = P[:, LIN5_COLS].astype(np.float64)
    z5 = (p5 - p5.mean(0)) / np.maximum(p5.std(0), 1e-12)
    valid5 = y_lin < 5
    pred5 = z5.argmax(1)
    cm5 = np.zeros((5, 5), dtype=np.int64)
    for t_idx, p_idx in zip(y_lin[valid5], pred5[valid5]):
        cm5[t_idx, p_idx] += 1
    n5 = cm5.sum(1)
    rec5 = np.diag(cm5) / np.maximum(n5, 1)
    mean_rec5 = float(rec5.mean())
    bal_acc5 = float(balanced_accuracy_score(y_lin[valid5], pred5[valid5])) if valid5.any() else 0.0
    aps5 = [average_precision_score((y_lin[valid5] == c).astype(int), p5[valid5, c]) for c in range(5) if (y_lin[valid5] == c).sum() > 0]
    return dict(
        P=P, Y=Yt, G=G,
        per_marker_r=per_r,
        macro_r=macro_r,
        cm5=cm5.tolist(),
        n5=n5.tolist(),
        rec5=rec5.tolist(),
        mean_rec5=mean_rec5,
        bal_acc5=bal_acc5,
        macro_prauc5=float(np.mean(aps5)) if aps5 else 0.0,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', default=os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm') + '/external/sbiad452_pack')
    ap.add_argument('--out', required=True)
    ap.add_argument('--test-donor', type=int, required=True, choices=[0, 1, 2])
    ap.add_argument('--mode', choices=['paired', 'unpaired'], default='unpaired')
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--anchor-frac', type=float, default=0.0)
    ap.add_argument('--anchor-w', type=float, default=1.0)
    ap.add_argument('--arch', choices=['convnext_base', 'resnet50'], default='convnext_base')
    ap.add_argument('--drop-path', type=float, default=0.3)
    ap.add_argument('--ema', type=float, default=0.995)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--max-test', type=int, default=0)
    ap.add_argument('--smoke-tiny', action='store_true')
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pack = Path(args.pack).resolve()

    with np.load(pack / 'labels.npz', allow_pickle=False) as d:
        names = [str(x) for x in d['names']]
        assert names == MARKERS
        raw = d['I_raw'].astype(np.float32)
        samp = d['sample'].astype(str)

    donor = donor_ids(samp)
    tr = np.flatnonzero(donor != args.test_donor)
    te = np.flatnonzero(donor == args.test_donor)
    if args.max_train:
        tr = np.sort(np.random.default_rng(args.seed + 1).choice(tr, min(args.max_train, len(tr)), replace=False))
    if args.max_test:
        te = np.sort(np.random.default_rng(args.seed + 2).choice(te, min(args.max_test, len(te)), replace=False))

    # Strictly inductive preprocessing: fit cofactors and z-score stats ONLY on observable training labels
    # (in unpaired B2 mode: strictly Subset B + anchors, NEVER Subset A image cells or test-donor labels).
    pools = None
    if args.mode == 'unpaired':
        pools = _split_donor_pools(tr, donor, anchor_frac=args.anchor_frac, seed=args.seed)
        _donor_pools, _anc_arr, _img_all, _lbl_all = pools
        label_stat_rows = np.sort(np.concatenate([_lbl_all, _anc_arr])) if len(_anc_arr) else _lbl_all
    else:
        label_stat_rows = tr

    c_tr = np.ones(9, dtype=np.float32)
    for j in range(9):
        v = raw[label_stat_rows, j]
        c_tr[j] = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1.0)
    yt = np.arcsinh(raw / c_tr)
    mu_tr = yt[label_stat_rows].mean(axis=0).astype(np.float32)
    sd_tr = (yt[label_stat_rows].std(axis=0) + 1e-6).astype(np.float32)
    y = ((yt - mu_tr) / sd_tr).astype(np.float32)

    lf_path = pack / 'lf.npy'
    imgs = np.load(lf_path, mmap_mode='r')
    sub_idx = np.sort(np.random.default_rng(args.seed).choice(tr, min(len(tr), 5000), replace=False))
    cen = np.asarray(imgs[sub_idx, :, 32:96, 32:96], dtype=np.float32)
    chan_scale = np.array([max(float(np.std(cen[:, c][cen[:, c] != 0])), 1e-3) for c in range(3)], np.float32)
    del cen
    scale = torch.tensor(chan_scale, device=args.device)[None, :, None, None]

    model = build_model(args.arch, args.drop_path, tiny=args.smoke_tiny).to(args.device)
    ema_obj = ModelEMA(model, decay=args.ema) if args.ema > 0 else None

    if args.mode == 'paired':
        plan = None
        steps_per_ep = max(1, len(tr) // args.bs)
    else:
        plan = build_b2_donor_bags(tr, raw, y, donor, args.K, alpha=args.alpha, anchor_frac=args.anchor_frac, seed=args.seed, bs=args.bs, pools=pools)
        steps_per_ep = plan['n_batches_per_epoch']
        # GPU sorted label banks and means for each bag (9 markers each)
        bag_y_sorted_gpu = [torch.as_tensor(bg['y_sorted'], dtype=torch.float32, device=args.device) for bg in plan['bags']]
        bag_y_mean_gpu = [torch.as_tensor(bg['y_mean'], dtype=torch.float32, device=args.device) for bg in plan['bags']]
        # Zero out B2 image-pool labels in training tensor so image cells' own fluorescence never enters training
        y_safe = y.copy()
        y_safe[plan['img_pool']] = 0.0

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total_steps, pct_start=max(0.1, 2 / max(total_steps, 3)))

    t0 = time.monotonic()
    rng_ep = np.random.default_rng(args.seed + 14580)
    if args.mode == 'paired':
        dl_tr = torch.utils.data.DataLoader(Cells(lf_path, tr), batch_size=args.bs, shuffle=True, drop_last=len(tr) >= args.bs,
                                            num_workers=args.workers, pin_memory=args.device == 'cuda')

    for ep in range(args.epochs):
        model.train()
        loss_sum = 0.0
        n_step = 0
        if args.mode == 'paired':
            y_dev = torch.as_tensor(y, dtype=torch.float32, device=args.device)
            for bx, br in dl_tr:
                bx = augment(bx.to(args.device) / scale)
                with torch.autocast(args.device, torch.bfloat16, enabled=args.device == 'cuda'):
                    h = model['enc'](bx)
                pred = model['head'](h.float())
                loss = (pred - y_dev[br.to(args.device)]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); sched.step()
                if ema_obj is not None:
                    ema_obj.update(model)
                loss_sum += float(loss.detach()); n_step += 1
        else:
            bags = plan['bags']
            n_bags = len(bags)
            bag_cycle = []
            while len(bag_cycle) < steps_per_ep:
                bag_cycle.extend(rng_ep.permutation(n_bags).tolist())
            bag_cycle = bag_cycle[:steps_per_ep]
            img_mmap = np.load(lf_path, mmap_mode='r')
            anc_rows = plan['anchor_rows']
            y_anc_dev = torch.as_tensor(y_safe, dtype=torch.float32, device=args.device) if len(anc_rows) else None
            for b_id in bag_cycle:
                bg = bags[b_id]
                rows_pick = rng_ep.choice(bg['img_rows'], size=args.bs, replace=len(bg['img_rows']) < args.bs)
                bx_np = np.array(img_mmap[rows_pick], dtype=np.float32)
                bx = augment(torch.from_numpy(bx_np).to(args.device) / scale)
                with torch.autocast(args.device, torch.bfloat16, enabled=args.device == 'cuda'):
                    h = model['enc'](bx)
                pred = model['head'](h.float())  # (bs, 9)
                l_mean = (pred.mean(dim=0) - bag_y_mean_gpu[b_id]).square().mean()
                p_sorted = torch.sort(pred, dim=0).values
                y_s = bag_y_sorted_gpu[b_id]
                q_targets = torch.stack([interp_quantiles_1d(y_s[:, j], len(p_sorted)) for j in range(9)], dim=1)
                l_ot = (p_sorted - q_targets).square().mean()
                loss = 0.5 * l_mean + 0.5 * l_ot

                if len(anc_rows) >= 8:
                    anc_bs = min(len(anc_rows), 64)
                    anc_pick = rng_ep.choice(anc_rows, size=anc_bs, replace=False)
                    ax_np = np.array(img_mmap[anc_pick], dtype=np.float32)
                    ax = augment(torch.from_numpy(ax_np).to(args.device) / scale)
                    with torch.autocast(args.device, torch.bfloat16, enabled=args.device == 'cuda'):
                        ah = model['enc'](ax)
                    apred = model['head'](ah.float())
                    anc_loss = (apred - y_anc_dev[torch.as_tensor(anc_pick, device=args.device)]).square().mean()
                    loss = loss + args.anchor_w * anc_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); sched.step()
                if ema_obj is not None:
                    ema_obj.update(model)
                loss_sum += float(loss.detach()); n_step += 1

        print(f"ep {ep+1}/{args.epochs} loss={loss_sum/max(n_step,1):.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    with (ema_obj.apply_to(model) if ema_obj is not None else nullcontext()):
        ev_res = eval_test_donor(model, lf_path, te, scale, y, raw, args.bs, args.device, args.workers)

    P = ev_res.pop('P'); Yt = ev_res.pop('Y'); G = ev_res.pop('G')
    np.savez_compressed(out / 'eval_preds.npz', P=P, Y=Yt, rows=G, sample=samp[G], names=np.asarray(MARKERS))
    out_meta = dict(
        status='complete',
        test_donor=args.test_donor,
        mode=args.mode,
        K=args.K if args.mode == 'unpaired' else 0,
        anchor_frac=args.anchor_frac,
        seed=args.seed,
        n_train=int(len(tr)),
        n_test=int(len(te)),
        elapsed_sec=float(time.monotonic() - t0),
        metrics=ev_res,
    )
    with (out / 'result.json').open('w') as f:
        json.dump(out_meta, f, indent=2)
    print(json.dumps(dict(status='complete', test_donor=args.test_donor, mode=args.mode, K=args.K,
                          anchor=args.anchor_frac, macro_r=ev_res['macro_r'], mean_rec5=ev_res['mean_rec5'])), flush=True)


if __name__ == '__main__':
    main()
