"""Origin: cc (Claude Code, 2026-12-13) - N149 matched single-dataset external baselines.
Purpose: Train matched single-corpus ConvNeXt + ResMLPHead baselines on each external dataset's exact
held-out validation split (`sbiad452`, `cleanet`, `bbbc045`, `guck`), writing `eval_*.npz` + `result.json`
in the exact schema of `scripts/train_lf.py --save-ext-eval 1`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import timm
import torch
import torch.nn as nn

from bsccm.coexp import CleanetData, CleanetSet
from bsccm.data import W, chan_list
from bsccm.decomp import convnext_ifc_features, convnext_ifc_stem, init_convnext_ifc_stem
from bsccm.ext_lineage import ExtLineagePack, masked_ext_lineage_ce, prep_and_augment
from bsccm.lineage import ResMLPHead, apply_ifc_lineage_labels, compute_ifc_lineage_labels, ext_lineage_ce
from bsccm.n133_portfolio import ModelEMA


def pearson(p: np.ndarray, y: np.ndarray) -> float:
    p = p - p.mean()
    y = y - y.mean()
    return float((p * y).sum() / (np.sqrt((p * p).sum() * (y * y).sum()) + 1e-9))


def _cls_metrics(logits_sub: np.ndarray, y_local: np.ndarray, k: int) -> dict:
    from sklearn.metrics import average_precision_score

    e = logits_sub - logits_sub.max(1, keepdims=True)
    probs = np.exp(e)
    probs /= probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    recs, precs, aps = [], [], []
    for c in range(k):
        yc = y_local == c
        if yc.any():
            recs.append(float((pred[yc] == c).mean()))
            pc = pred == c
            precs.append(float(yc[pc].mean()) if pc.any() else 0.0)
            aps.append(float(average_precision_score(yc.astype(int), probs[:, c])))
    return dict(
        bal_acc=float(np.mean(recs)) if recs else 0.0,
        macro_prec=float(np.mean(precs)) if precs else 0.0,
        macro_prauc=float(np.mean(aps)) if aps else 0.0,
    )


def _augment_128(x: torch.Tensor, scale: torch.Tensor, gen: torch.Generator, train: bool) -> torch.Tensor:
    return prep_and_augment(x, scale, gen, train=train, target_size=128)


class _IFCSimpleData:
    """Minimal leak-checked S-BIAD452 loader matching train_lf.py splits."""

    def __init__(self, root: str, train_donors: str, test_donor: str):
        self.path = os.path.realpath(os.path.join(root, "lf.npy"))
        with np.load(os.path.join(root, "labels.npz"), allow_pickle=False) as z:
            self.names = [str(n) for n in z["names"]]
            self.sample = z["sample"].astype(str)
            self.donor = np.array([s.split("_")[0] for s in self.sample])
            y = z["Y"].astype(np.float32)
            self.scale = z["chan_scale"].astype(np.float32)
            self.mask = np.isfinite(y) & (z["mask"].astype(bool) if "mask" in z else True)
        self.y = np.where(self.mask, y, 0.0).astype(np.float32)
        tr_req = sorted({d.strip() for d in train_donors.split(",") if d.strip()} - {test_donor})
        self.train_donors = tr_req
        self.test_donor = test_donor
        self.tr = np.flatnonzero(np.isin(self.donor, tr_req))
        self.ev = np.flatnonzero(self.donor == test_donor)
        if np.intersect1d(self.tr, self.ev).size or (self.donor[self.tr] == test_donor).any():
            raise AssertionError("IFC donor leakage")


class _IFCSet(torch.utils.data.Dataset):
    def __init__(self, pack: _IFCSimpleData, train: bool):
        self.pack = pack
        self.train = train
        self.rows = pack.tr if train else pack.ev
        self.x = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        g = int(self.rows[i])
        if self.train and self.pack.donor[g] == self.pack.test_donor:
            raise AssertionError("IFC test donor requested in training")
        if self.x is None:
            self.x = np.load(self.pack.path, mmap_mode="r", allow_pickle=False)
        return torch.from_numpy(np.array(self.x[g], dtype=np.float32)), torch.from_numpy(self.pack.y[g]), torch.from_numpy(self.pack.mask[g]), g

    def __getstate__(self):
        return {**self.__dict__, "x": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", required=True, choices=["sbiad452", "cleanet", "bbbc045", "guck"])
    ap.add_argument("--arch", default="convnext_base")
    ap.add_argument("--init-ssl", default=os.path.join(W, "runs/n129_ssl_cnxb_mc200_ex0/encoder_final.pt"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--enc-lr-mult", type=float, default=0.25)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--head-mlp", type=int, default=512)
    ap.add_argument("--timm-drop-path", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ext-ifc-train", default="sample0,sample1")
    ap.add_argument("--ext-ifc-val", default="sample2")
    ap.add_argument("--cleanet-train", default="HD PBMC,HD BM 1,AML BM 1,AML BM 2,AML BM 3,AML BM 4")
    ap.add_argument("--cleanet-val", default="HD BM 2")
    ap.add_argument("--bbbc-val", default="CRF130,CRF132")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    enc = timm.create_model(a.arch, pretrained=False, num_classes=0, in_chans=48, drop_path_rate=a.timm_drop_path)
    enc.load_state_dict(torch.load(a.init_ssl, map_location="cpu", weights_only=True), strict=True)
    nf = enc.num_features
    ch = chan_list("all", 1)
    bf_rows = [i for i, c in enumerate(ch) if c == 0]
    stem = convnext_ifc_stem(enc)
    init_convnext_ifc_stem(stem, enc, bf_rows)

    mods = {"enc": enc, "stem": stem}
    aug_gen = torch.Generator().manual_seed(a.seed + 500)

    if a.dataset == "sbiad452":
        data = _IFCSimpleData(os.path.join(W, "external/sbiad452_pack"), a.ext_ifc_train, a.ext_ifc_val)
        lin_tr_y, lin_w, lin_meta = compute_ifc_lineage_labels(data.y, data.names, data.tr, seed=a.seed)
        lin_ev_y = apply_ifc_lineage_labels(data.y, data.names, data.ev, lin_meta)
        lin_tr_t = torch.as_tensor(lin_tr_y, dtype=torch.long, device=dev)
        lin_w_t = torch.as_tensor(lin_w, dtype=torch.float32, device=dev)
        scale_t = torch.as_tensor(data.scale, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        mods["reg"] = ResMLPHead(nf, 9, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(nf, 9)
        mods["lin"] = ResMLPHead(nf, 6, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(nf, 6)
        dl_tr = torch.utils.data.DataLoader(
            _IFCSet(data, True), batch_size=a.bs, shuffle=True, drop_last=True,
            num_workers=a.workers, pin_memory=(dev == "cuda"),
            generator=torch.Generator().manual_seed(a.seed + 10),
        )
        dl_ev = torch.utils.data.DataLoader(
            _IFCSet(data, False), batch_size=a.bs, shuffle=False,
            num_workers=a.workers, pin_memory=(dev == "cuda"),
        )
        steps_per_ep = len(dl_tr)
    elif a.dataset == "cleanet":
        data = CleanetData(os.path.join(W, "external/cleanet_pack"), a.cleanet_train, test_donors=a.cleanet_val)
        scale_t = torch.as_tensor(data.scale, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        mods["reg"] = ResMLPHead(nf, 7, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(nf, 7)
        dl_tr = torch.utils.data.DataLoader(
            CleanetSet(data, True), batch_size=a.bs, shuffle=True, drop_last=True,
            num_workers=min(4, a.workers), pin_memory=(dev == "cuda"),
            generator=torch.Generator().manual_seed(a.seed + 11),
        )
        dl_ev = torch.utils.data.DataLoader(
            CleanetSet(data, False), batch_size=a.bs, shuffle=False,
            num_workers=min(4, a.workers), pin_memory=(dev == "cuda"),
        )
        steps_per_ep = len(dl_tr)
    else:
        val_d = [d.strip() for d in a.bbbc_val.split(",") if d.strip()] if a.dataset == "bbbc045" else None
        tr_pk = ExtLineagePack(a.dataset, exclude_donors=val_d)
        ev_pk = ExtLineagePack(a.dataset, only_donors=val_d) if a.dataset == "bbbc045" else ExtLineagePack("guck", eval_split=True)
        scale_t = tr_pk.chan_scale.to(dev)
        mods["lin"] = ResMLPHead(nf, 6, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(nf, 6)
        steps_per_ep = max(len(tr_pk.rows) // a.bs, 1)
        pack_rng = np.random.default_rng(a.seed + 12)

    model = nn.ModuleDict(mods).to(dev)
    ema = ModelEMA(model, a.ema) if a.ema > 0 else None
    enc_p = [p for n, p in model.named_parameters() if n.startswith(("enc.", "stem."))]
    head_p = [p for n, p in model.named_parameters() if not n.startswith(("enc.", "stem."))]
    opt = torch.optim.AdamW(
        [{"params": enc_p, "lr": a.lr * a.enc_lr_mult}, {"params": head_p, "lr": a.lr}],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [a.lr * a.enc_lr_mult, a.lr], total_steps=a.epochs * steps_per_ep, pct_start=0.1
    )

    def feat(x_t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(dev, torch.bfloat16, enabled=(dev == "cuda")):
            return convnext_ifc_features(model["enc"], model["stem"], x_t).float()

    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        aug_gen.manual_seed(a.seed + 500 + ep)
        tl = 0.0
        if a.dataset in ("sbiad452", "cleanet"):
            for x, y, m, g in dl_tr:
                x = _augment_128(x.to(dev, non_blocking=True), scale_t, aug_gen, True)
                y, m = y.to(dev, non_blocking=True), m.to(dev, non_blocking=True).float()
                h = feat(x)
                p = model["reg"](h)
                per_m = ((p - y).square() * m).sum(0) / m.sum(0).clamp_min(1.0)
                loss = per_m[m.any(0)].mean()
                if a.dataset == "sbiad452":
                    loss = loss + 0.20 * ext_lineage_ce(model["lin"](h)[:, :6], lin_tr_t[g.to(dev)], lin_w_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tl += float(loss.detach())
        else:
            pack_rng = np.random.default_rng(a.seed + 12 + ep * 31)
            for _ in range(steps_per_ep):
                x, y = tr_pk.sample_batch(a.bs, pack_rng)
                x = _augment_128(x.to(dev, non_blocking=True), scale_t, aug_gen, True)
                loss = masked_ext_lineage_ce(model["lin"](feat(x))[:, :6], y.to(dev), tr_pk.active_cols)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tl += float(loss.detach())
        print(f"[{a.dataset}] ep {ep+1}/{a.epochs} loss={tl/steps_per_ep:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # Final EMA evaluation
    ctx = ema.apply_to(model) if ema is not None else __import__("contextlib").nullcontext()
    summary = {"dataset": a.dataset, "secs": time.time() - t0, "args": vars(a)}
    with ctx, torch.no_grad():
        model.eval()
        if a.dataset == "sbiad452":
            ps, ls, gs = [], [], []
            for x, _y, _m, g in dl_ev:
                h = feat(_augment_128(x.to(dev, non_blocking=True), scale_t, aug_gen, False))
                ps.append(model["reg"](h).cpu().numpy())
                ls.append(model["lin"](h).cpu().numpy())
                gs.append(g.numpy())
            p, lp, g = np.concatenate(ps), np.concatenate(ls), np.concatenate(gs)
            y, m = data.y[g], data.mask[g]
            np.savez(a.out + "/eval_ifc.npz", P=p, Y=y, M=m, G=g, sample=data.sample[g], names=np.array(data.names))
            np.savez(a.out + "/eval_ifc_lin.npz", L_lin=lp, Y_lin=lin_ev_y[g], G=g, sample=data.sample[g])
            rs = {nm: pearson(p[m[:, j], j], y[m[:, j], j]) for j, nm in enumerate(data.names) if m[:, j].sum() >= 2}
            summary["r_by_marker"] = rs
            summary["r_mean"] = float(np.mean(list(rs.values())))
            val_m = lin_ev_y[g] >= 0
            summary.update(_cls_metrics(lp[val_m, :5], lin_ev_y[g][val_m], 5))
        elif a.dataset == "cleanet":
            ps, gs = [], []
            for x, _y, _m, g in dl_ev:
                h = feat(_augment_128(x.to(dev, non_blocking=True), scale_t, aug_gen, False))
                ps.append(model["reg"](h).cpu().numpy())
                gs.append(g.numpy())
            p, g = np.concatenate(ps), np.concatenate(gs)
            y, m = data.y[g], data.mask[g]
            np.savez(a.out + "/eval_cleanet.npz", P=p, Y=y, M=m, G=g, sample=data.sample[g], names=np.array(data.names))
            rs = {nm: pearson(p[m[:, j], j], y[m[:, j], j]) for j, nm in enumerate(data.names) if m[:, j].sum() >= 2}
            summary["r_by_marker"] = rs
            summary["r_mean"] = float(np.mean(list(rs.values())))
        else:
            ls, ys, gs = [], [], []
            for x_b, y_b, r_b in ev_pk.iter_eval_batches(a.bs):
                h = feat(_augment_128(x_b.to(dev, non_blocking=True), scale_t, aug_gen, False))
                ls.append(model["lin"](h).cpu().numpy())
                ys.append(y_b.numpy())
                gs.append(r_b)
            lp, yy, gg = np.concatenate(ls), np.concatenate(ys), np.concatenate(gs)
            np.savez(a.out + f"/eval_{a.dataset}.npz", L_lin=lp, Y=yy, G=gg, active_cols=np.array(ev_pk.active_cols))
            lut = {c: i for i, c in enumerate(ev_pk.active_cols)}
            y_loc = np.array([lut[int(c)] for c in yy], dtype=np.int64)
            summary.update(_cls_metrics(lp[:, ev_pk.active_cols], y_loc, len(ev_pk.active_cols)))
            summary["n_eval"] = int(len(yy))
            summary["donors"] = ev_pk.donor_names_used

    with open(a.out + "/result.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("FINAL", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
