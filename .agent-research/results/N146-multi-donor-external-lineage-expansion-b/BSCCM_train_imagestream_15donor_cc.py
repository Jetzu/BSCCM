#!/usr/bin/env python3
"""Origin: cc (Claude Code, 2026-12-13) - N146 Part 2: 15-donor ImageStream LODO scaling benchmark.
Purpose: Evaluate whether scaling same-instrument ImageStream training donors from 2 (S-BIAD452 only) to 15
(S-BIAD452 2 training donors + BBBC045 13 donors, all purely label-free [BF, BF, SSC]) lifts unseen held-out
S-BIAD452 donor 4-lineage (T, B, Mono, Neutro) and 5-lineage (+NK) classification balanced accuracy, macro PR-AUC,
and T-vs-B AUROC under identical ConvNeXt-B regularization (DropPath 0.3, EMA 0.995).
Zero test-donor access; uses only BBBC045 ch5/ch1 and S-BIAD452 BF/SSC (no ch3 fluorescence).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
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
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from bsccm.n133_portfolio import ModelEMA
from bsccm.ext_lineage import ExtLineagePack, masked_ext_lineage_ce, prep_and_augment

sys.path.insert(0, str(glob.glob(ROOT + "/.agent-research/results/N087-*")[0] + "/codex"))
import n087_sandbox_eval as SE

MARKERS = ["CD15", "Siglec8", "CD14", "CD19", "CD3", "CD45", "CD4", "CD56", "CD8"]
MI = {m: i for i, m in enumerate(MARKERS)}
LIN6_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Other"]
LIN4_COLS = (0, 1, 3, 4)  # T, B, Mono, Neutro shared between S-BIAD452 & BBBC045


def donor_ids(samples):
    out = []
    for s in samples:
        m = re.fullmatch(r"sample([012])(?:_(?:early|late))?", str(s))
        if m is None:
            raise ValueError(f"Unrecognised sample {s!r}")
        out.append(int(m[1]))
    return np.asarray(out)


def map_gate_to_6lin(types):
    m = {"T4": 0, "T8": 0, "Tother": 0, "B": 1, "NK": 2, "mono": 3, "neut": 4}
    return np.asarray([m.get(str(t), 5) for t in types], dtype=np.int64)


def make_backbone(arch="convnext_base", drop_path=0.3):
    import timm
    enc = timm.create_model(arch, pretrained=False, in_chans=3, num_classes=0, drop_path_rate=drop_path)
    return enc, enc.num_features


def aug_batch(x, aug_gen, train=True):
    if x.shape[-2] != 128 or x.shape[-1] != 128:
        x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
    if not train:
        return x
    n = x.shape[0]
    rots = torch.randint(0, 4, (n,), generator=aug_gen)
    flips = torch.randint(0, 2, (n,), generator=aug_gen)
    gains = torch.empty((n, 1, 1, 1), dtype=torch.float32).uniform_(0.9, 1.1, generator=aug_gen).to(x.device)
    codes = (rots + 4 * flips).to(x.device)
    out = torch.empty_like(x)
    for code in range(8):
        sel = codes == code
        if sel.any():
            part = torch.rot90(x[sel], code % 4, (-2, -1))
            out[sel] = part.flip(-1) if code >= 4 else part
    return out * gains


def load_sbiad452_lodo(pack_dir, test_donor):
    lab = np.load(os.path.join(pack_dir, "labels.npz"), allow_pickle=False)
    samp = lab["sample"]
    raw = lab["I_raw"].astype(np.float64)
    did = donor_ids(samp)
    tr = np.flatnonzero(did != int(test_donor))
    te = np.flatnonzero(did == int(test_donor))

    # Build [BF1, BF1, SSC] 3-channel match to BBBC045 [BF, BF, DF] layout (using BF1+SSC, plus BF2 if preferred;
    # here we keep BF1, BF2, SSC on S-BIAD452? Wait: BF1 and BF2 are physically nearly identical ImageStream BF, so
    # mapping ch=[0, 1, 2] -> [BF1, BF2, SSC] vs BBBC045 [BF, BF, DF] gives identical channel semantics!)
    scale = np.maximum(np.asarray(lab["chan_scale"], dtype=np.float32), 1e-3).reshape(1, 3, 1, 1)

    # Fit lineage gates strictly on training donors (never test donor!)
    types_tr = SE.gate(raw[tr].astype(np.float64))
    y_tr6 = map_gate_to_6lin(types_tr)
    y_tr5 = np.where(y_tr6 < 5, y_tr6, -1)

    # Reg targets strictly from training donor stats
    c_tr = np.empty(len(MARKERS), dtype=np.float64)
    for j in range(len(MARKERS)):
        v = raw[tr, j]
        c_tr[j] = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1.0)
    ya = np.arcsinh(raw / c_tr[None, :])
    mu = ya[tr].mean(0)
    sd = np.maximum(ya[tr].std(0), 1e-6)
    y_reg = ((ya - mu) / sd).astype(np.float32)

    types_te = SE.gate(raw[te].astype(np.float64))
    y_te6 = map_gate_to_6lin(types_te)

    return dict(
        lf_path=os.path.join(pack_dir, "lf.npy"),
        scale=scale,
        tr=tr,
        te=te,
        y_reg=y_reg,
        y_tr5=y_tr5,
        y_te6=y_te6,
    )


@torch.no_grad()
def evaluate_lodo(model, data, bs, device):
    model.eval()
    mmap = np.load(data["lf_path"], mmap_mode="r")
    scale_dev = torch.as_tensor(data["scale"], device=device)
    te = data["te"]
    if hasattr(evaluate_lodo, "_max_eval") and evaluate_lodo._max_eval > 0:
        te = te[: evaluate_lodo._max_eval]
    logits_list, reg_list = [], []
    aug_gen = torch.Generator().manual_seed(0)
    for s in range(0, len(te), bs):
        idx = te[s : s + bs]
        x = torch.from_numpy(np.array(mmap[idx], dtype=np.float32)).to(device) / scale_dev
        x = aug_batch(x, aug_gen, train=False)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            h = model["enc"](x)
        hf = h.float()
        logits_list.append(model["lin"](hf).cpu().numpy())
        reg_list.append(model["reg"](hf).cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    preg = np.concatenate(reg_list, axis=0)
    y_te6_s = data["y_te6"][: len(te)]
    y_reg_te = data["y_reg"][te]

    # 5-lineage (T, B, NK, Mono, Neutro) metrics on raw uncalibrated logits (inductive, no test Z-score leak!)
    m5 = y_te6_s < 5
    pred5 = logits[m5].argmax(axis=1)
    bal5_raw = float(balanced_accuracy_score(y_te6_s[m5], pred5))
    probs5 = torch.softmax(torch.from_numpy(logits[m5]), dim=1).numpy()
    ap5 = [average_precision_score((y_te6_s[m5] == c).astype(int), probs5[:, c]) for c in range(5) if (y_te6_s[m5] == c).any()]
    prauc5 = float(np.mean(ap5)) if ap5 else 0.0

    # 4-lineage (T, B, Mono, Neutro — shared directly with BBBC045)
    m4 = np.isin(y_te6_s, LIN4_COLS)
    y4_local = np.searchsorted(np.asarray(LIN4_COLS), y_te6_s[m4])
    sub4 = logits[m4][:, LIN4_COLS]
    bal4_raw = float(balanced_accuracy_score(y4_local, sub4.argmax(axis=1)))
    p4 = torch.softmax(torch.from_numpy(sub4), dim=1).numpy()
    ap4 = [average_precision_score((y4_local == c).astype(int), p4[:, c]) for c in range(4) if (y4_local == c).any()]
    prauc4 = float(np.mean(ap4)) if ap4 else 0.0

    # Also Z-scored 5-lin and 4-lin + T_vs_B AUROC
    l5_z = (logits[m5] - logits[m5].mean(0)) / np.maximum(logits[m5].std(0), 1e-6)
    bal5_z = float(balanced_accuracy_score(y_te6_s[m5], l5_z.argmax(axis=1)))
    m_tb = np.isin(y_te6_s, (0, 1))
    auc_tb = float(roc_auc_score((y_te6_s[m_tb] == 0).astype(int), logits[m_tb, 0] - logits[m_tb, 1])) if (y_te6_s[m_tb] == 0).any() and (y_te6_s[m_tb] == 1).any() else 0.5

    per_r = {}
    for j, mname in enumerate(MARKERS):
        a, b = preg[:, j] - preg[:, j].mean(), y_reg_te[:, j] - y_reg_te[:, j].mean()
        per_r[mname] = float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))

    return dict(
        bal4_raw=bal4_raw,
        prauc4=prauc4,
        bal5_raw=bal5_raw,
        bal5_z=bal5_z,
        prauc5=prauc5,
        auc_tb=auc_tb,
        macro_r=float(np.mean(list(per_r.values()))),
        per_r=per_r,
        logits=logits,
        y_te6=y_te6_s,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    wdef = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    ap.add_argument("--pack", default=os.path.join(wdef, "external/sbiad452_pack"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-donor", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--arm", choices=["ifc_only", "ifc_bbbc045"], required=True)
    ap.add_argument("--ext-w", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--drop-path", type=float, default=0.3)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps-per-ep", type=int, default=0, help="For CPU smoke test (>0 caps steps)")
    ap.add_argument("--max-eval", type=int, default=0, help="For CPU smoke test (>0 caps eval cells)")
    args = ap.parse_args(argv)
    evaluate_lodo._max_eval = args.max_eval

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    aug_gen = torch.Generator().manual_seed(args.seed + 1460)
    ext_rng = np.random.default_rng(args.seed + 1461)

    data = load_sbiad452_lodo(args.pack, args.test_donor)
    bbbc = ExtLineagePack("bbbc045", work_dir=wdef) if args.arm == "ifc_bbbc045" else None
    if bbbc is not None:
        bbbc_scale = bbbc.chan_scale.to(args.device)

    enc, nf = make_backbone("convnext_base", drop_path=args.drop_path)
    model = nn.ModuleDict({"enc": enc, "lin": nn.Linear(nf, 5), "reg": nn.Linear(nf, 9)}).to(args.device)
    ema = ModelEMA(model, decay=args.ema) if args.ema > 0 else None

    tr_lin_idx = data["tr"][data["y_tr5"] >= 0]
    y_tr5_sub = data["y_tr5"][data["y_tr5"] >= 0]
    cnt5 = np.bincount(y_tr5_sub, minlength=5).astype(np.float64)
    w5 = torch.tensor(cnt5.sum() / (5.0 * np.maximum(cnt5, 1.0)), dtype=torch.float32, device=args.device).clamp(max=6.0)
    by_c5 = [tr_lin_idx[y_tr5_sub == c] for c in range(5)]

    steps_per_ep = max(1, len(data["tr"]) // args.bs)
    if args.max_steps_per_ep > 0:
        steps_per_ep = min(steps_per_ep, args.max_steps_per_ep)
    total_steps = args.epochs * steps_per_ep
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.01)

    mmap = np.load(data["lf_path"], mmap_mode="r")
    scale_dev = torch.as_tensor(data["scale"], device=args.device)
    y_reg_dev = torch.as_tensor(data["y_reg"], dtype=torch.float32, device=args.device)

    t0 = time.monotonic()
    for ep in range(args.epochs):
        model.train()
        lsum = 0.0
        for st in range(steps_per_ep):
            # Reg batch + class-balanced S-BIAD452 lineage batch
            reg_rows = rng.choice(data["tr"], size=args.bs, replace=False)
            x_reg = torch.from_numpy(np.array(mmap[reg_rows], dtype=np.float32)).to(args.device) / scale_dev
            x_reg = aug_batch(x_reg, aug_gen, train=True)
            with torch.autocast(args.device, torch.bfloat16, enabled=args.device == "cuda"):
                hr = model["enc"](x_reg)
            l_reg = (model["reg"](hr.float()) - y_reg_dev[torch.as_tensor(reg_rows, device=args.device)]).square().mean()

            # Paired S-BIAD452 5-lineage supervision
            lin_rows, lin_y = [], []
            per_c = args.bs // 5
            for c in range(5):
                n_take = per_c + (1 if c < args.bs % 5 else 0)
                lin_rows.append(rng.choice(by_c5[c], size=n_take, replace=len(by_c5[c]) < n_take))
                lin_y.append(np.full(n_take, c, dtype=np.int64))
            lr_idx = np.concatenate(lin_rows)
            x_lin = torch.from_numpy(np.array(mmap[lr_idx], dtype=np.float32)).to(args.device) / scale_dev
            x_lin = aug_batch(x_lin, aug_gen, train=True)
            with torch.autocast(args.device, torch.bfloat16, enabled=args.device == "cuda"):
                hl = model["enc"](x_lin)
            l_ifc = F.cross_entropy(model["lin"](hl.float()), torch.from_numpy(np.concatenate(lin_y)).to(args.device), weight=w5)

            opt.zero_grad(set_to_none=True)
            loss = l_reg + 0.5 * l_ifc
            loss.backward()

            if bbbc is not None:
                xb_raw, yb = bbbc.sample_batch(args.bs, ext_rng)
                xb = prep_and_augment(xb_raw.to(args.device), bbbc_scale, aug_gen, train=True, target_size=128)
                with torch.autocast(args.device, torch.bfloat16, enabled=args.device == "cuda"):
                    hb = model["enc"](xb)
                # Active cols in 5-class head: T=0, B=1, Mono=3, Neutro=4 (NK=2 untouched)
                l_bb = masked_ext_lineage_ce(model["lin"](hb.float()), yb.to(args.device), LIN4_COLS)
                (args.ext_w * l_bb).backward()
                lsum += float((loss.detach() + args.ext_w * l_bb.detach()))
            else:
                lsum += float(loss.detach())

            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)

        print(f"ep {ep+1}/{args.epochs} loss={lsum/steps_per_ep:.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    with (ema.apply_to(model) if ema is not None else nullcontext()):
        res = evaluate_lodo(model, data, args.bs, args.device)

    logits = res.pop("logits")
    y_te6 = res.pop("y_te6")
    np.savez_compressed(os.path.join(args.out, "eval_preds.npz"), logits=logits, y_te6=y_te6)
    meta = dict(
        status="complete",
        arm=args.arm,
        test_donor=args.test_donor,
        seed=args.seed,
        elapsed_sec=float(time.monotonic() - t0),
        metrics=res,
    )
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({"status": "complete", "arm": args.arm, "test_donor": args.test_donor, **{k: round(res[k], 4) for k in ("bal4_raw", "bal5_raw", "bal5_z", "prauc4", "prauc5", "auc_tb", "macro_r")}}), flush=True)


if __name__ == "__main__":
    main()
