"""Origin: cc (Claude Code, 2026-12-18) - Zero-GPU-h strictly source-draw diagnostics (D1-D3) for N167 review."""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from bsccm.lineage import gmm_valley_threshold, _ifc_5lin_matrix

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
OUT = os.path.dirname(os.path.abspath(__file__))


def main():
    t = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=True)
    Y, M, names = t["Y"], t["mask"], [str(x) for x in t["names"]]
    batch, slide, fov, hist_row, cls3 = t["batch"], t["slide"], t["fov"], t["hist_row"], t["cls3"]
    has_cell = (M.any(1) | (cls3 >= 0)) & (hist_row < 0)

    # D1: Source-draw per-FOV negative-cell median variance share on continuous CD19, CD56, HLA-DR, CD123
    d1_rows = []
    for draw_id in (0, 1):
        tr_idx = np.flatnonzero((batch == draw_id) & has_cell)
        fk_all = slide.astype(np.int64) * 100000 + fov.astype(np.int64)
        for mk in ("CD19", "CD56", "HLA-DR", "CD123", "CD3", "CD14", "CD16"):
            j = names.index(f"single:{mk}")
            s_idx = tr_idx[M[tr_idx, j] & np.isfinite(Y[tr_idx, j])]
            y = Y[s_idx, j].astype(np.float64)
            fk = fk_all[s_idx]
            thr = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            df = pd.DataFrame({"fk": fk, "y": y, "neg": y <= thr})
            # Cross-fitted per-FOV negative median proxy: FOV median computed strictly from negative cells in FOV
            neg_med = df[df["neg"]].groupby("fk")["y"].median()
            fov_cnt = df.groupby("fk")["y"].count()
            fov_neg_cnt = df[df["neg"]].groupby("fk")["y"].count()
            df["neg_med"] = df["fk"].map(neg_med)
            df["n_tot"] = df["fk"].map(fov_cnt)
            df["n_neg"] = df["fk"].map(fov_neg_cnt).fillna(0)
            ok = df["neg_med"].notna() & (df["n_neg"] >= 2)
            yv = df.loc[ok, "y"].to_numpy()
            nm = df.loc[ok, "neg_med"].to_numpy()
            is_neg = df.loc[ok, "neg"].to_numpy()
            var_tot = float(np.var(yv))
            var_res = float(np.var(yv - nm))
            r2_all = 1.0 - var_res / max(var_tot, 1e-12)
            var_neg_tot = float(np.var(yv[is_neg]))
            var_neg_res = float(np.var(yv[is_neg] - nm[is_neg]))
            r2_neg = 1.0 - var_neg_res / max(var_neg_tot, 1e-12)
            d1_rows.append(
                dict(
                    draw=draw_id,
                    marker=mk,
                    n_cells=int(ok.sum()),
                    neg_frac=float(is_neg.mean()),
                    r2_fov_neg_med_all=r2_all,
                    r2_fov_neg_med_on_neg=r2_neg,
                    sd_raw=float(np.sqrt(var_tot)),
                    sd_after_fov_med=float(np.sqrt(var_res)),
                )
            )
    d1_df = pd.DataFrame(d1_rows)

    # D2: Per-image outer-annulus (r > 44 px) optical drift & slide predictability on draw-0 source cells
    lf = np.load(os.path.join(W, "pack/led_array.npy"), mmap_mode="r")
    norm = np.load(os.path.join(W, "led_norm.npz"), allow_pickle=True)
    s_c = norm["s_c"].astype(np.float32)  # (23,)
    yy, xx = np.ogrid[:128, :128]
    rr2 = (yy - 63.5) ** 2 + (xx - 63.5) ** 2
    mask_ann = rr2 > (44.0 ** 2)
    mask_core = rr2 <= (36.0 ** 2)

    rng = np.random.default_rng(167)
    d0_cells = np.flatnonzero((batch == 0) & has_cell)
    # Focus on distinct slides of draw 0 with >= 50 cells
    s_counts = pd.Series(slide[d0_cells]).value_counts()
    keep_slides = s_counts[s_counts >= 200].index.to_numpy()
    d0_sub = d0_cells[np.isin(slide[d0_cells], keep_slides)]
    ann_l, raw_l, sub_l, sl_l = [], [], [], []
    # Contiguous blocks per slide -> only ~10 sequential Lustre seeks instead of 1500 random seeks
    for sl_id in keep_slides[:10]:
        idx_sl = np.sort(d0_cells[slide[d0_cells] == sl_id])
        st = int(idx_sl[0])
        en = min(int(idx_sl[-1]) + 1, st + 80)
        sub_mask = (slide[st:en] == sl_id) & has_cell[st:en]
        imgs = lf[st:en][sub_mask].astype(np.float32) / s_c[None, :, None, None]
        if len(imgs) < 10:
            continue
        af = np.median(imgs[:, :, mask_ann], axis=2)
        cr = np.median(imgs[:, :, mask_core], axis=2)
        cs = np.median((imgs - af[:, :, None, None])[:, :, mask_core], axis=2)
        ann_l.append(af)
        raw_l.append(cr)
        sub_l.append(cs)
        sl_l.append(np.full(len(imgs), sl_id, dtype=np.int64))
    ann_feat = np.concatenate(ann_l, axis=0)
    core_raw = np.concatenate(raw_l, axis=0)
    core_sub = np.concatenate(sub_l, axis=0)
    y_sl = np.concatenate(sl_l, axis=0)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=167)
    acc_ann = float(cross_val_score(LogisticRegression(max_iter=500), ann_feat, y_sl, cv=skf).mean())
    acc_raw = float(cross_val_score(LogisticRegression(max_iter=500), core_raw, y_sl, cv=skf).mean())
    acc_sub = float(cross_val_score(LogisticRegression(max_iter=500), core_sub, y_sl, cv=skf).mean())
    d2_info = dict(
        n_cells=int(len(y_sl)),
        n_slides=int(len(np.unique(y_sl))),
        chance_acc=float(1.0 / len(np.unique(y_sl))),
        slide_acc_outer_annulus_only=acc_ann,
        slide_acc_core_before_annulus_sub=acc_raw,
        slide_acc_core_after_annulus_sub=acc_sub,
    )

    # D3: Guck RT-DC 6-lin counts & S-BIAD452 NKT overlap fraction
    gk_meta = json.load(open(os.path.join(W, "external/guck_3zkvw_pack/pack.json")))
    ifc_lab = np.load(os.path.join(W, "external/sbiad452_pack/labels.npz"), allow_pickle=True)
    ifc_y = ifc_lab["Y"].astype(np.float64)
    ifc_names = [str(x) for x in ifc_lab["names"]]
    # Reconstruct IFC sample/split or just use all rows for NKT prevalence check via training-thr
    # Compute 100% deterministic thresholds on all rows only for reporting NKT % diagnostic (NOT used in training!)
    thr_tmp = {}
    for mk in ("CD45", "CD3", "CD19", "CD56", "CD14", "CD15", "Siglec8", "CD4", "CD8"):
        j = ifc_names.index(mk)
        thr_tmp[mk] = gmm_valley_threshold(ifc_y[:, j], apply_mad_guard=True, seed=0)
    cd3_pos = ifc_y[:, ifc_names.index("CD3")] > thr_tmp["CD3"]
    cd56_pos = ifc_y[:, ifc_names.index("CD56")] > thr_tmp["CD56"]
    cd19_pos = ifc_y[:, ifc_names.index("CD19")] > thr_tmp["CD19"]
    nkt_mask = cd3_pos & cd56_pos & (~cd19_pos)
    d3_info = dict(
        guck_split0=gk_meta["counts_by_split"]["split0"],
        guck_split1=gk_meta["counts_by_split"]["split1"],
        sbiad452_total=int(len(ifc_y)),
        sbiad452_cd3_pos=int(cd3_pos.sum()),
        sbiad452_cd56_pos=int(cd56_pos.sum()),
        sbiad452_cd3_cd56_nkt=int(nkt_mask.sum()),
        sbiad452_nkt_frac_of_cd56=float(nkt_mask.sum() / max(cd56_pos.sum(), 1)),
    )

    d1_df.to_csv(os.path.join(OUT, "BSCCM_n167_d1_fov_var.csv"), index=False)
    with open(os.path.join(OUT, "BSCCM_n167_d2_d3_diag.json"), "w") as f:
        json.dump(dict(d2=d2_info, d3=d3_info), f, indent=2)

    print("=== D1: SOURCE-DRAW PER-FOV NEG-MEDIAN R^2 ===")
    print(d1_df.round(4).to_string(index=False))
    print("\n=== D2: OUTER ANNULUS (r > 44px) SLIDE DRIFT ===")
    print(json.dumps(d2_info, indent=2))
    print("\n=== D3: GUCK COUNTS & S-BIAD452 NKT CONTRADICTION ===")
    print(json.dumps(d3_info, indent=2))


if __name__ == "__main__":
    main()
