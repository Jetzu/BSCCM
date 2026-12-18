#!/usr/bin/env python3
"""Origin: cc (Claude Code, 2026-12-18) - N172: Frozen DinoBloom-L SSL + Entropic/Fused Gromov-Wasserstein OT + Multi-D Sliced Wasserstein on S-BIAD452 unpaired not-1:1 LODO.
Matches N145's exact 3-donor LODO splits, Dirichlet bag composer, hierarchical 5-lineage evaluation, and inductive constraints (zero test-donor leakage).
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import random
import re
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from bsccm.encoders import LFBackbone
from bsccm.unpaired_ot import entropic_gw, kmeans_prototypes, sliced_wasserstein_loss

sys.path.insert(0, str(glob.glob(str(ROOT / ".agent-research/results/N087-*"))[0] + "/codex"))
import n087_sandbox_eval as SE

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
OUT_RES = Path(__file__).resolve().parent
RUN_DIR = Path(f"{W}/runs/n172_unpaired_gw")
MARKERS = ["CD15", "Siglec8", "CD14", "CD19", "CD3", "CD45", "CD4", "CD56", "CD8"]
MI = {m: i for i, m in enumerate(MARKERS)}
LIN6_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Other"]
LIN5_NAMES = ["T", "B", "NK", "Mono", "Neutro"]


def donor_ids(samples):
    out = []
    for s in samples:
        m = re.fullmatch(r"sample([012])(?:_(?:early|late))?", str(s))
        if m is None:
            raise ValueError(f"Unrecognised sample {s!r}")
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
    out = np.full(len(types), 5, dtype=np.int64)
    out[np.isin(types, ("T4", "T8", "Tother"))] = 0
    out[types == "B"] = 1
    out[types == "NK"] = 2
    out[types == "mono"] = 3
    out[types == "neut"] = 4
    return out


def extract_dinobloom_features(pack_dir: str, feat_path: Path, bs: int = 512):
    """Extract frozen DinoBloom-L (self-supervised blood-cell foundation encoder, zero labels) features for S-BIAD452."""
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    if feat_path.exists() and feat_path.stat().st_size > 100_000_000:
        print(f"Cached frozen DinoBloom-L features found: {feat_path}", flush=True)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = LFBackbone("dinobloom_l", in_chans=3, drop_path=0.0).to(device).eval()
    pe = enc.make_ext_patch_embed(3).to(device).eval()

    with np.load(os.path.join(pack_dir, "labels.npz"), allow_pickle=False) as d:
        scale = torch.tensor(d["chan_scale"].astype(np.float32), device=device).view(1, 3, 1, 1)
    lf = np.load(os.path.join(pack_dir, "lf.npy"), mmap_mode="r")
    N = len(lf)
    out = np.empty((N, enc.num_features), dtype=np.float16)
    with torch.no_grad():
        for st in range(0, N, bs):
            en = min(st + bs, N)
            xb = torch.from_numpy(np.array(lf[st:en], dtype=np.float32)).to(device) / scale
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                h = enc.forward_ext(xb, pe)
            out[st:en] = h.float().cpu().numpy().astype(np.float16)
            if (st // bs) % 100 == 0:
                print(f"Extract DinoBloom-L {en}/{N}", flush=True)
    tmp = str(feat_path) + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, str(feat_path))
    print(f"Saved frozen DinoBloom-L features: {feat_path} {out.shape}", flush=True)


class SSLRegressor(nn.Module):
    def __init__(self, in_dim: int = 1024, hid: int = 512, out_dim: int = 9, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hid, hid // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(hid // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _split_donor_pools(tr: np.ndarray, donor: np.ndarray, anchor_frac: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(int(seed) + 14550)
    tr = np.sort(np.asarray(tr, dtype=np.int64))
    train_donors = sorted(np.unique(donor[tr]).tolist())
    donor_pools, anc_all, img_all, lbl_all = [], [], [], []
    for d_id in train_donors:
        sel_d = np.flatnonzero(donor[tr] == d_id)
        perm_d = rng.permutation(len(sel_d))
        n_anc = int(round(anchor_frac * len(perm_d)))
        anc_rows = np.sort(tr[sel_d[perm_d[:n_anc]]]) if n_anc > 0 else np.zeros((0,), dtype=np.int64)
        rem = perm_d[n_anc:]
        half = len(rem) // 2
        a_rows = np.sort(tr[sel_d[rem[:half]]])
        b_rows = np.sort(tr[sel_d[rem[half:]]])
        assert np.intersect1d(a_rows, b_rows).size == 0
        donor_pools.append((int(d_id), anc_rows, a_rows, b_rows))
        if len(anc_rows):
            anc_all.append(anc_rows)
        img_all.append(a_rows)
        lbl_all.append(b_rows)
    anchor_arr = np.sort(np.concatenate(anc_all)) if anc_all else np.zeros((0,), dtype=np.int64)
    img_pool = np.sort(np.concatenate(img_all))
    lbl_pool = np.sort(np.concatenate(lbl_all))
    assert np.intersect1d(img_pool, lbl_pool).size == 0
    return donor_pools, anchor_arr, img_pool, lbl_pool


def build_b2_donor_bags(tr, raw, y, donor, k_samples, alpha=0.5, anchor_frac=0.0, seed=0, pools=None):
    donor_pools, anchor_arr, img_all, lbl_all = pools if pools is not None else _split_donor_pools(tr, donor, anchor_frac, seed)
    rng = np.random.default_rng(int(seed) + 14551)
    bags = []
    for d_id, _anc, a_rows, b_rows in donor_pools:
        a_lin = map_gate_to_6lin(SE.gate(raw[a_rows].astype(np.float64)))
        b_lin = map_gate_to_6lin(SE.gate(raw[b_rows].astype(np.float64)))
        active_cls = [c for c in range(6) if (a_lin == c).sum() >= 5 and (b_lin == c).sum() >= 5]
        a_by_c = {c: a_rows[a_lin == c] for c in active_cls}
        b_by_c = {c: b_rows[b_lin == c] for c in active_cls}
        base_prop = np.array([(b_lin == c).sum() for c in active_cls], dtype=np.float64)
        base_prop /= base_prop.sum()
        for k_idx in range(k_samples):
            if k_samples == 1:
                weights = base_prop
            else:
                conc = np.clip(np.maximum(alpha, 0.05) * (len(active_cls) * base_prop), 0.15, None)
                weights = rng.dirichlet(conc)
            n_img_c = rng.multinomial(4000, weights)
            n_lbl_c = rng.multinomial(8000, weights)
            bag_img = rng.permutation(np.concatenate([rng.choice(a_by_c[c], size=int(nc), replace=True) for c, nc in zip(active_cls, n_img_c) if nc > 0])).astype(np.int64)
            bag_lbl = np.concatenate([rng.choice(b_by_c[c], size=int(nc), replace=True) for c, nc in zip(active_cls, n_lbl_c) if nc > 0])
            bags.append(dict(donor=int(d_id), k_idx=int(k_idx), img_rows=bag_img, y_bank=y[bag_lbl].astype(np.float32)))
    return dict(bags=bags, anchor_rows=anchor_arr, img_pool=img_all, lbl_pool=lbl_all)


def compute_gw_pseudo_targets(X_tr_norm, img_pool, lbl_pool, anchor_rows, y_safe, n_proto=160, eps=0.015, alpha_fuse=0.0, seed=0):
    """Fit PCA(32) on unpaired morphology pool A ONLY, cluster A & label pool B into M=160 prototypes, and run Entropic/Fused-GW."""
    pca = PCA(n_components=32, random_state=int(seed))
    rng_p = np.random.default_rng(int(seed) + 77)
    fit_sub = rng_p.choice(img_pool, size=min(len(img_pool), 40000), replace=False)
    pca.fit(X_tr_norm[fit_sub])
    Xa_red = pca.transform(X_tr_norm[img_pool]).astype(np.float32)
    Xa_red = Xa_red / np.maximum(Xa_red.std(0, keepdims=True), 1e-6)
    cx, lab_x, px = kmeans_prototypes(Xa_red, n_proto=n_proto, seed=seed)

    Yb = y_safe[lbl_pool].astype(np.float32)
    cy, lab_y, py = kmeans_prototypes(Yb, n_proto=n_proto, seed=seed + 1)

    Cx = cdist(cx, cx, metric="euclidean")
    Cy = cdist(cy, cy, metric="euclidean")

    M_fuse = None
    if len(anchor_rows) > 0 and alpha_fuse > 0.0:
        std_pca = np.maximum(pca.transform(X_tr_norm[fit_sub]).std(0, keepdims=True), 1e-6)
        Xanc_red = pca.transform(X_tr_norm[anchor_rows]).astype(np.float32) / std_pca
        d2 = cdist(Xanc_red, cx, metric="sqeuclidean")
        anc_proto = d2.argmin(1)
        y_anc = y_safe[anchor_rows]
        M_fuse = np.full((len(cx), len(cy)), 0.0, dtype=np.float64)
        covered = np.zeros(len(cx), dtype=bool)
        for p_id in range(len(cx)):
            sel = anc_proto == p_id
            if sel.any():
                y_bar = y_anc[sel].mean(0, keepdims=True)
                M_fuse[p_id] = cdist(y_bar, cy, metric="sqeuclidean")[0]
                covered[p_id] = True
        med_c = float(np.median(M_fuse[covered])) if covered.any() else 1.0
        M_fuse[~covered] = med_c

    T, gw_obj = entropic_gw(Cx, Cy, px, py, eps=eps, max_iter=55, M_fuse=M_fuse, alpha=alpha_fuse, n_random_restarts=4, seed=seed)
    # Barycentric projection Y_hat(proto) and prototype confidence weight (inverse normalized entropy)
    row_sum = np.maximum(T.sum(1, keepdims=True), 1e-12)
    P_cond = T / row_sum
    Y_proto = P_cond @ cy
    ent = -(P_cond * np.log(np.maximum(P_cond, 1e-12))).sum(1) / max(np.log(len(cy)), 1.0)
    conf_proto = np.clip(1.0 - ent, 0.05, 1.0)
    Y_pseudo = np.zeros((len(X_tr_norm), 9), dtype=np.float32)
    W_pseudo = np.zeros(len(X_tr_norm), dtype=np.float32)
    Y_pseudo[img_pool] = Y_proto[lab_x].astype(np.float32)
    W_pseudo[img_pool] = conf_proto[lab_x].astype(np.float32)
    print(f"  GW OT solved: n_proto={len(cx)} alpha_fuse={alpha_fuse} gw_obj={gw_obj:.5f} mean_conf={conf_proto.mean():.3f}", flush=True)
    return Y_pseudo, W_pseudo


def eval_predictions(P, y_true, raw_te):
    per_r = {m: pearson(P[:, j], y_true[:, j]) for j, m in enumerate(MARKERS)}
    macro_r = float(np.mean([v for v in per_r.values() if v is not None]))
    types_te = SE.gate(raw_te.astype(np.float64))
    y_lin = map_gate_to_6lin(types_te)
    LIN5_COLS = [MI[m] for m in ("CD3", "CD19", "CD56", "CD14", "CD15")]
    p5 = P[:, LIN5_COLS].astype(np.float64)
    z5 = (p5 - p5.mean(0)) / np.maximum(p5.std(0), 1e-12)
    valid5 = y_lin < 5
    pred5 = z5.argmax(1)
    cm5 = np.zeros((5, 5), dtype=np.int64)
    for ti, pi in zip(y_lin[valid5], pred5[valid5]):
        cm5[ti, pi] += 1
    n5 = cm5.sum(1)
    rec5 = np.diag(cm5) / np.maximum(n5, 1)
    bal_acc5 = float(balanced_accuracy_score(y_lin[valid5], pred5[valid5]))
    aps5 = [average_precision_score((y_lin[valid5] == c).astype(int), p5[valid5, c]) for c in range(5) if (y_lin[valid5] == c).sum() > 0]
    return dict(macro_r=macro_r, bal_acc5=bal_acc5, mean_rec5=float(rec5.mean()), macro_prauc5=float(np.mean(aps5)), per_r=per_r, cm5=cm5, rec5=rec5)


def run_arm_on_donor(arm_name: str, cfg: dict, feats: np.ndarray, raw: np.ndarray, samp: np.ndarray, test_donor: int, seed: int = 0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    donor = donor_ids(samp)
    tr = np.flatnonzero(donor != test_donor)
    te = np.flatnonzero(donor == test_donor)

    mode = cfg["mode"]
    anchor_frac = float(cfg.get("anchor_frac", 0.0))
    pools = None
    if mode == "unpaired":
        pools = _split_donor_pools(tr, donor, anchor_frac=anchor_frac, seed=seed)
        _, anc_arr, img_pool, lbl_pool = pools
        stat_rows = np.sort(np.concatenate([lbl_pool, anc_arr])) if len(anc_arr) else lbl_pool
        x_stat_rows = np.sort(np.concatenate([img_pool, anc_arr])) if len(anc_arr) else img_pool
    else:
        anc_arr = tr
        img_pool = tr
        lbl_pool = tr
        stat_rows = tr
        x_stat_rows = tr

    # Standardize Y strictly from observable labels (Subset B + anchors)
    c_tr = np.ones(9, dtype=np.float32)
    for j in range(9):
        v = raw[stat_rows, j]
        c_tr[j] = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1.0)
    yt = np.arcsinh(raw / c_tr)
    mu_y = yt[stat_rows].mean(axis=0).astype(np.float32)
    sd_y = (yt[stat_rows].std(axis=0) + 1e-6).astype(np.float32)
    y = ((yt - mu_y) / sd_y).astype(np.float32)

    # Zero out subset A true targets so they can never touch training
    y_safe = y.copy()
    if mode == "unpaired":
        y_safe[img_pool] = 0.0

    # Standardize X strictly from training image features
    xf = feats.astype(np.float32)
    mu_x = xf[x_stat_rows].mean(axis=0, keepdims=True)
    sd_x = np.maximum(xf[x_stat_rows].std(axis=0, keepdims=True), 1e-5)
    X_norm = (xf - mu_x) / sd_x
    X_gpu = torch.as_tensor(X_norm, dtype=torch.float32, device=device)

    torch.manual_seed(seed + test_donor * 100)
    model = SSLRegressor(in_dim=X_norm.shape[1], hid=512, out_dim=9, drop=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 5e-4), weight_decay=1e-4)

    if mode == "paired":
        Y_gpu = torch.as_tensor(y_safe, dtype=torch.float32, device=device)
        tr_t = torch.as_tensor(tr, dtype=torch.long, device=device)
        bs = 512
        epochs = cfg.get("epochs", 25)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ep in range(epochs):
            model.train()
            perm = tr_t[torch.randperm(len(tr_t), device=device)]
            for st in range(0, len(perm), bs):
                idx = perm[st : st + bs]
                p = model(X_gpu[idx])
                loss = F.mse_loss(p, Y_gpu[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
    else:
        plan = build_b2_donor_bags(tr, raw, y_safe, donor, k_samples=cfg["K"], alpha=cfg.get("alpha", 0.5), anchor_frac=anchor_frac, seed=seed, pools=pools)
        Y_pseudo, W_pseudo = compute_gw_pseudo_targets(
            X_norm, img_pool, lbl_pool, anc_arr, y_safe,
            n_proto=cfg.get("n_proto", 160),
            eps=cfg.get("gw_eps", 0.015),
            alpha_fuse=cfg.get("alpha_fuse", 0.0),
            seed=seed + test_donor,
        )
        Yp_gpu = torch.as_tensor(Y_pseudo, dtype=torch.float32, device=device)
        Wp_gpu = torch.as_tensor(W_pseudo, dtype=torch.float32, device=device)
        Yanc_gpu = torch.as_tensor(y_safe, dtype=torch.float32, device=device)
        anc_t = torch.as_tensor(anc_arr, dtype=torch.long, device=device) if len(anc_arr) else None
        bags_gpu = [
            (torch.as_tensor(b["img_rows"], dtype=torch.long, device=device), torch.as_tensor(b["y_bank"], dtype=torch.float32, device=device))
            for b in plan["bags"]
        ]
        epochs = cfg.get("epochs", 35)
        steps_per_ep = max(len(bags_gpu) * 6, 120)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng_t = np.random.default_rng(seed + test_donor + 500)
        bs_bag = 384
        for ep in range(epochs):
            model.train()
            # Decay GW barycentric pseudo-label weight slightly in later epochs while SWD sharpens full joint distribution
            w_gw = cfg.get("w_gw", 1.0) * (1.0 - 0.3 * (ep / max(epochs - 1, 1)))
            w_swd = cfg.get("w_swd", 1.0)
            w_anc = cfg.get("w_anc", 2.0)
            for _step in range(steps_per_ep):
                bi = int(rng_t.integers(0, len(bags_gpu)))
                img_bag, y_bank = bags_gpu[bi]
                sel_i = img_bag[torch.randint(0, len(img_bag), (bs_bag,), device=device)]
                sel_y = y_bank[torch.randint(0, len(y_bank), (bs_bag,), device=device)]
                pred = model(X_gpu[sel_i])
                l_swd = sliced_wasserstein_loss(pred, sel_y, n_proj=64)
                l_gw = (Wp_gpu[sel_i].unsqueeze(1) * (pred - Yp_gpu[sel_i]).square()).mean()
                loss = w_swd * l_swd + w_gw * l_gw
                if anc_t is not None and len(anc_t) > 0 and w_anc > 0:
                    a_take = anc_t[torch.randint(0, len(anc_t), (min(256, len(anc_t)),), device=device)]
                    loss = loss + w_anc * F.mse_loss(model(X_gpu[a_take]), Yanc_gpu[a_take])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        te_t = torch.as_tensor(te, dtype=torch.long, device=device)
        P_te = model(X_gpu[te_t]).cpu().numpy()
    res = eval_predictions(P_te, y[te], raw[te])
    print(f"[N172 donor={test_donor} {arm_name:12s}] macro_r={res['macro_r']:.4f} bal_acc5={res['bal_acc5']:.4f} prauc5={res['macro_prauc5']:.4f}", flush=True)
    return res


def get_arms():
    return [
        ("paired_ssl", "Paired LODO (DinoBloom-L)", dict(mode="paired", K=1, anchor_frac=0.0, epochs=25)),
        ("gw_k1", "Unpaired K=1 (GW+SWD, 0% anc.)", dict(mode="unpaired", K=1, anchor_frac=0.0, alpha_fuse=0.0, w_gw=1.0, w_swd=1.0, w_anc=0.0, epochs=35)),
        ("swd_k16", "Unpaired K=16 (SWD only, 0% anc.)", dict(mode="unpaired", K=16, anchor_frac=0.0, alpha_fuse=0.0, w_gw=0.0, w_swd=2.0, w_anc=0.0, epochs=35)),
        ("gw_swd_k16", "Unpaired K=16 (GW+SWD, 0% anc.)", dict(mode="unpaired", K=16, anchor_frac=0.0, alpha_fuse=0.0, w_gw=0.25, w_swd=2.0, w_anc=0.0, epochs=35)),
        ("fgw_k1_a05", "Unpaired K=1 + 0.5% anc. (FGW)", dict(mode="unpaired", K=1, anchor_frac=0.005, alpha_fuse=0.35, w_gw=1.0, w_swd=1.0, w_anc=2.0, epochs=35)),
        ("fgw_k1_a1", "Unpaired K=1 + 1% anc. (FGW)", dict(mode="unpaired", K=1, anchor_frac=0.01, alpha_fuse=0.45, w_gw=1.0, w_swd=1.0, w_anc=2.5, epochs=35)),
        ("fgw_k16_a1", "Unpaired K=16 + 1% anc. (FGW)", dict(mode="unpaired", K=16, anchor_frac=0.01, alpha_fuse=0.45, w_gw=0.5, w_swd=2.0, w_anc=2.5, epochs=35)),
    ]


def aggregate():
    arms = get_arms()
    per_donor, cm_rows, sum_rows = [], [], []
    for arm_nm, arm_lbl, _ in arms:
        ds = []
        for d in (0, 1, 2):
            p = RUN_DIR / f"fold_d{d}_{arm_nm}.npz"
            assert p.exists(), f"Missing {p}"
            z = np.load(p, allow_pickle=True)
            ds.append(z)
            pr = z["per_r"].item()
            per_donor.append(dict(
                arm=arm_nm, label=arm_lbl, donor=d,
                macro_r=float(z["macro_r"]), bal_acc5=float(z["bal_acc5"]),
                mean_rec5=float(z["mean_rec5"]), macro_prauc5=float(z["macro_prauc5"]),
                **{f"r_{m}": float(pr[m]) for m in MARKERS},
            ))
            cm = z["cm5"].astype(np.float64)
            cm_pct = 100.0 * cm / np.maximum(cm.sum(1, keepdims=True), 1.0)
            for ti, tn in enumerate(LIN5_NAMES):
                for pi, pn in enumerate(LIN5_NAMES):
                    cm_rows.append(dict(arm=arm_nm, label=arm_lbl, donor=d, true=tn, pred=pn, row_pct=float(cm_pct[ti, pi])))

        # Summed cm5 & mean metrics across 3 donors (same schema as N145)
        cm_tot = sum(z["cm5"] for z in ds)
        cm_pct_tot = 100.0 * cm_tot / np.maximum(cm_tot.sum(1, keepdims=True), 1.0)
        for ti, tn in enumerate(LIN5_NAMES):
            for pi, pn in enumerate(LIN5_NAMES):
                cm_rows.append(dict(arm=arm_nm, label=arm_lbl, donor=-1, true=tn, pred=pn, row_pct=float(cm_pct_tot[ti, pi])))
        rec_tot = np.diag(cm_pct_tot) / 100.0
        sum_rows.append(dict(
            arm=arm_nm, label=arm_lbl,
            macro_r=float(np.mean([float(z["macro_r"]) for z in ds])),
            mean_rec5=float(np.mean([float(z["mean_rec5"]) for z in ds])),
            bal_acc5=float(np.mean([float(z["bal_acc5"]) for z in ds])),
            macro_prauc5=float(np.mean([float(z["macro_prauc5"]) for z in ds])),
            **{f"r_{m}": float(np.mean([float(z["per_r"].item()[m]) for z in ds])) for m in MARKERS},
            **{f"rec_{nm}": float(rec_tot[i]) for i, nm in enumerate(LIN5_NAMES)},
        ))
    pd.DataFrame(per_donor).to_csv(OUT_RES / "BSCCM_n172_unpaired_per_donor.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT_RES / "BSCCM_n172_unpaired_cm5.csv", index=False)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_RES / "BSCCM_n172_unpaired_summary.csv", index=False)
    print("\n=== N172 UNPAIRED GW/SWD 3-DONOR LODO SUMMARY ===")
    print(df_sum[["arm", "label", "macro_r", "bal_acc5", "macro_prauc5", "rec_T", "rec_B", "rec_NK"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-ssl", action="store_true")
    ap.add_argument("--run-lodo", action="store_true")
    ap.add_argument("--donor", type=int, default=-1, choices=[-1, 0, 1, 2])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pack_dir = f"{W}/external/sbiad452_pack"
    feat_path = RUN_DIR / "sbiad452_dinobloom_feats.npy"
    if args.extract_ssl:
        extract_dinobloom_features(pack_dir, feat_path)
    if args.run_lodo:
        assert args.donor in (0, 1, 2), "Pass --donor 0|1|2"
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        feats = np.load(feat_path, mmap_mode="r")
        with np.load(os.path.join(pack_dir, "labels.npz"), allow_pickle=False) as d:
            raw = d["I_raw"].astype(np.float32)
            samp = d["sample"].astype(str)
        for arm_nm, _lbl, cfg in get_arms():
            res = run_arm_on_donor(arm_nm, cfg, feats, raw, samp, args.donor, seed=args.seed)
            np.savez(
                RUN_DIR / f"fold_d{args.donor}_{arm_nm}.npz",
                macro_r=res["macro_r"], bal_acc5=res["bal_acc5"], mean_rec5=res["mean_rec5"],
                macro_prauc5=res["macro_prauc5"], per_r=res["per_r"], cm5=res["cm5"], rec5=res["rec5"],
            )
    if args.aggregate:
        aggregate()


if __name__ == "__main__":
    main()
