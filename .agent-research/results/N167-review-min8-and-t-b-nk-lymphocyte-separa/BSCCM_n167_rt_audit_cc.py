"""Origin: cc (Claude Code, 2026-12-18) - Red-Team 0-GPU-h audit: within-FOV vs pooled r (A1) & GPUNorm annulus R^2 (A2)."""
from __future__ import annotations

import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from bsccm.gpu_norm import GPUNorm

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
OUT = os.path.dirname(os.path.abspath(__file__))


def _load_ens2(tmpl, d):
    zs = [np.load(f"{W}/runs/{tmpl.format(s=s, d=d)}/eval_preds.npz") for s in (0, 1)]
    return zs[0]["G"], np.mean([z["P"].astype(np.float64) for z in zs], 0)


def main():
    t = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=True)
    Y, M, names = t["Y"], t["mask"], [str(x) for x in t["names"]]
    slide, fov = t["slide"], t["fov"]

    # A1: r_within_fov vs r_pooled on saved N159 (and E14 baseline) split-2 predictions
    mks = ["CD19", "CD56", "HLA-DR", "CD123", "CD3", "CD14", "CD16"]
    a1_rows = []
    for label, tmpl in [("N159 ConvNeXt-B S2", "n159_s2_cnxb_s{s}_{d}"), ("N148 ConvNeXt-B", "n148_cnxb_s{s}_{d}")]:
        for d in ("b10", "b01"):
            G, P = _load_ens2(tmpl, d)
            fk = slide[G].astype(np.int64) * 100000 + fov[G].astype(np.int64)
            for mk in mks:
                j = names.index(f"single:{mk}")
                v = M[G, j] & np.isfinite(Y[G, j])
                pv, yv, fkv = P[v, j], Y[G[v], j].astype(np.float64), fk[v]
                r_pooled = float(np.corrcoef(pv, yv)[0, 1])
                df = pd.DataFrame({"fk": fkv, "p": pv, "y": yv})
                df["cnt"] = df.groupby("fk")["y"].transform("count")
                sub = df[df["cnt"] >= 3].copy()
                r_pooled_ge3 = float(np.corrcoef(sub["p"], sub["y"])[0, 1])
                pw = sub["p"] - sub.groupby("fk")["p"].transform("mean")
                yw = sub["y"] - sub.groupby("fk")["y"].transform("mean")
                r_within_fov = float(np.corrcoef(pw, yw)[0, 1])
                r_fov_means = float(np.corrcoef(sub.groupby("fk")["p"].mean(), sub.groupby("fk")["y"].mean())[0, 1])
                a1_rows.append(
                    dict(
                        arm=label,
                        dir=d,
                        marker=mk,
                        n_cells=int(v.sum()),
                        n_cells_ge3=int(len(sub)),
                        r_pooled=r_pooled,
                        r_pooled_ge3=r_pooled_ge3,
                        r_within_fov=r_within_fov,
                        r_fov_means=r_fov_means,
                    )
                )
    a1_df = pd.DataFrame(a1_rows)
    a1_mean = a1_df.groupby(["arm", "marker"], sort=False)[["r_pooled", "r_pooled_ge3", "r_within_fov", "r_fov_means"]].mean().reset_index()

    # A2: GPUNorm outer-annulus (r > 44 px) residual drift check on N159 b10 CD19/CD56 eval cells (contiguous seeks)
    gn = GPUNorm("cpu")
    lf = np.load(os.path.join(W, "pack/led_array.npy"), mmap_mode="r")
    dpc = np.load(os.path.join(W, "pack/dpc.npy"), mmap_mode="r")
    G10, P10 = _load_ens2("n159_s2_cnxb_s{s}_{d}", "b10")
    pos_in_g = np.full(len(Y), -1, dtype=np.int64)
    pos_in_g[G10] = np.arange(len(G10))
    yy, xx = np.ogrid[:128, :128]
    mask_ann = ((yy - 63.5) ** 2 + (xx - 63.5) ** 2) > (44.0 ** 2)

    a2 = {}
    for mk in ("CD19", "CD56"):
        j = names.index(f"single:{mk}")
        rows = G10[M[G10, j] & np.isfinite(Y[G10, j])]
        # Take up to 400 sorted rows per slide (~contiguous range slices per slide)
        sl_ids = np.unique(slide[rows])
        sel_rows = []
        for s_id in sl_ids:
            rs = np.sort(rows[slide[rows] == s_id])[:400]
            sel_rows.append(rs)
        sel_rows = np.concatenate(sel_rows)
        # Contiguous slice per slide block
        feats = []
        valid_rows = []
        # Take up to 4 contiguous 600-row blocks within that slide so n >= 200
        for s_id in sl_ids:
            rs_all = np.sort(rows[slide[rows] == s_id])
            for k_blk in range(0, min(len(rs_all), 240), 60):
                rs_blk = rs_all[k_blk:]
                st = int(rs_blk[0])
                rs = rs_blk[rs_blk < st + 600]
                if len(rs) < 10:
                    continue
                en = int(rs[-1]) + 1
                raw_blk = np.asarray(lf[st:en]).view(np.int16)
                dpc_blk = np.asarray(dpc[st:en])
                rel = rs - st
                with torch.no_grad():
                    x_gn = gn(torch.from_numpy(raw_blk[rel]), torch.from_numpy(dpc_blk[rel]), torch.from_numpy(rs), "all", False, shift=0).numpy()
                ann = np.median(x_gn[:, :23, mask_ann], axis=2)  # (N, 23) LED channels only
                feats.append(ann)
                valid_rows.append(rs)
        X_ann = np.concatenate(feats, axis=0)
        vr = np.concatenate(valid_rows)
        idx_g = pos_in_g[vr]
        err = Y[vr, j].astype(np.float64) - P10[idx_g, j]
        # 5-fold CV R^2 of residual on annulus medians
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=5, shuffle=True, random_state=167)
        pred_e = np.zeros_like(err)
        for tr_i, te_i in kf.split(X_ann):
            reg = Ridge(alpha=10.0).fit(X_ann[tr_i], err[tr_i])
            pred_e[te_i] = reg.predict(X_ann[te_i])
        r2_err = float(1.0 - np.var(err - pred_e) / max(np.var(err), 1e-12))
        a2[mk] = dict(n=int(len(vr)), err_sd=float(np.std(err)), cv_r2_annulus_on_err=r2_err)

    a1_df.to_csv(os.path.join(OUT, "BSCCM_n167_rt_a1_within_fov.csv"), index=False)
    with open(os.path.join(OUT, "BSCCM_n167_rt_audit.json"), "w") as f:
        json.dump(dict(a1_mean=a1_mean.to_dict(orient="records"), a2_annulus_residual_r2=a2), f, indent=2)

    print("=== A1: WITHIN-FOV vs POOLED PEARSON r ===")
    print(a1_mean.round(4).to_string(index=False))
    print("\n=== A2: GPUNorm ANNULUS RESIDUAL R^2 ON N159 b10 ===")
    print(json.dumps(a2, indent=2))


if __name__ == "__main__":
    main()
