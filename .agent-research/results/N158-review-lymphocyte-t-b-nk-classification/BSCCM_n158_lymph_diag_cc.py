"""Origin: cc (Claude Code, 2026-12-15) - Save reproducible gate-contamination & lymphocyte error tables for N158 review."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
sys.path.insert(0, str(ROOT))
from bsccm.lineage import LINEAGE_MARKERS, LINEAGE_NAMES, gmm_valley_threshold

OUT = ROOT / ".agent-research/results/N158-review-lymphocyte-t-b-nk-classification"
OUT.mkdir(parents=True, exist_ok=True)
W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")


def main():
    npz = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=False)
    Y, M = npz["Y"], npz["mask"]
    names = [str(x) for x in npz["names"]]
    FOV, BATCH, HIST_ROW, CLS3 = npz["fov"], npz["batch"], npz["hist_row"], npz["cls3"]
    HAS = (M.any(1) | (CLS3 >= 0)) & (HIST_ROW < 0)

    j_g16 = names.index("grp:CD16")
    j_glym = names.index("grp:CD3/CD19/CD56")
    j_14 = names.index("single:CD14")
    j_af = names.index("autofl")

    gate_rows = []
    for b in (0, 1):
        tr = np.where((BATCH == b) & HAS)[0]
        for nm, mk in zip(LINEAGE_NAMES, LINEAGE_MARKERS):
            j = names.index("single:" + mk)
            v = M[tr, j] & np.isfinite(Y[tr, j])
            rows = tr[v]
            y = Y[rows, j].astype(np.float64)
            f = FOV[rows]
            tu_glob = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pg = y > tu_glob
            cnt = pd.Series(y).groupby(f).transform("count").to_numpy()
            med = pd.Series(y).groupby(f).transform("median").to_numpy()
            y_wf = np.where(cnt >= 3, y - med, y)
            tu_wf = gmm_valley_threshold(y_wf, apply_mad_guard=(mk != "CD16"), seed=0)
            pw = y_wf > tu_wf
            both = pg & pw
            og = pg & (~pw)
            ow = (~pg) & pw
            gate_rows.append(
                dict(
                    batch=b,
                    lineage=nm,
                    marker=mk,
                    n_total=int(len(rows)),
                    thr_glob=float(tu_glob),
                    thr_wf=float(tu_wf),
                    n_glob_pos=int(pg.sum()),
                    n_wf_pos=int(pw.sum()),
                    n_both=int(both.sum()),
                    n_only_glob=int(og.sum()),
                    pct_only_glob=float(100.0 * og.sum() / max(pg.sum(), 1)),
                    n_only_wf=int(ow.sum()),
                    n_fov_total=int(len(np.unique(f))),
                    n_fov_only_glob=int(len(np.unique(f[og]))) if og.any() else 0,
                )
            )
    pd.DataFrame(gate_rows).to_csv(OUT / "BSCCM_n158_gate_audit.csv", index=False)

    err_rows = []
    for d, tb in [("b10", 0), ("b01", 1)]:
        z0 = np.load(f"{W}/runs/n157_s2_lymph_s0_{d}/eval_preds.npz")
        z1 = np.load(f"{W}/runs/n157_s2_lymph_s1_{d}/eval_preds.npz")
        G = z0["G"]
        P = 0.5 * (z0["P"] + z1["P"])
        L = 0.5 * (z0["L"] + z1["L"])
        p_sbl = 0.5 * (
            np.load(f"{W}/runs/n151_sbl_s0_{d}/eval_preds.npz")["L"]
            + np.load(f"{W}/runs/n151_sbl_s1_{d}/eval_preds.npz")["L"]
        )
        p_c3 = np.mean(
            [
                np.mean([np.load(f"{W}/runs/n148_cnxb_s{s}_{d}/eval_preds.npz")["L"] for s in range(3)], 0),
                np.mean([np.load(f"{W}/runs/n148_cnxl_s{s}_{d}/eval_preds.npz")["L"] for s in range(3)], 0),
                np.mean([np.load(f"{W}/runs/n148_cnxs_s{s}_{d}/eval_preds.npz")["L"] for s in range(2)], 0),
            ],
            0,
        )
        L_mix = 0.25 * L + 0.25 * p_c3 + 0.50 * p_sbl
        is_lym_morph = (P[:, j_glym] > P[:, j_g16]) & (P[:, j_glym] > P[:, j_14])
        is_neut_morph = (P[:, j_g16] > P[:, j_glym]) & (P[:, j_g16] > P[:, j_14])
        p6_mix = np.argmax(L_mix, axis=1)

        pos_g = {}
        for nm, mk in zip(LINEAGE_NAMES, LINEAGE_MARKERS):
            j = names.index("single:" + mk)
            s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
            y = Y[G[s], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos_g[nm] = s[y > tu]

        err_rows.append(
            dict(
                direction=d,
                test_batch=tb,
                std_LT=float(L_mix[:, 0].std()),
                std_LB=float(L_mix[:, 1].std()),
                std_LNK=float(L_mix[:, 2].std()),
                std_LMono=float(L_mix[:, 3].std()),
                std_LNeut=float(L_mix[:, 4].std()),
                std_LBaso=float(L_mix[:, 5].std()),
                corr_LNK_af_in_trueT=float(np.corrcoef(L_mix[pos_g["T"], 2], P[pos_g["T"], j_af])[0, 1]),
                corr_LNK_minus_LT_af_in_trueT=float(np.corrcoef(L_mix[pos_g["T"], 2] - L_mix[pos_g["T"], 0], P[pos_g["T"], j_af])[0, 1]),
                corr_LNK_af_in_trueNK=float(np.corrcoef(L_mix[pos_g["NK"], 2], P[pos_g["NK"], j_af])[0, 1]),
                auroc_T_vs_B=float(roc_auc_score(np.r_[np.ones(len(pos_g["T"])), np.zeros(len(pos_g["B"]))], np.r_[L_mix[pos_g["T"], 0] - L_mix[pos_g["T"], 1], L_mix[pos_g["B"], 0] - L_mix[pos_g["B"], 1]])),
                auroc_T_vs_NK=float(roc_auc_score(np.r_[np.ones(len(pos_g["T"])), np.zeros(len(pos_g["NK"]))], np.r_[L_mix[pos_g["T"], 0] - L_mix[pos_g["T"], 2], L_mix[pos_g["NK"], 0] - L_mix[pos_g["NK"], 2]])),
                auroc_B_vs_NK=float(roc_auc_score(np.r_[np.ones(len(pos_g["B"])), np.zeros(len(pos_g["NK"]))], np.r_[L_mix[pos_g["B"], 1] - L_mix[pos_g["B"], 2], L_mix[pos_g["NK"], 1] - L_mix[pos_g["NK"], 2]])),
                B_to_Neut_rate=float((p6_mix[pos_g["B"]] == 4).mean()),
                NK_to_T_rate=float((p6_mix[pos_g["NK"]] == 0).mean()),
                T_to_NK_rate=float((p6_mix[pos_g["T"]] == 2).mean()),
                morph_lymph_in_B_glob=float(is_lym_morph[pos_g["B"]].mean()),
                morph_neut_in_B_glob=float(is_neut_morph[pos_g["B"]].mean()),
            )
        )
    pd.DataFrame(err_rows).to_csv(OUT / "BSCCM_n158_lymph_errors.csv", index=False)
    print("WROTE:", OUT / "BSCCM_n158_gate_audit.csv", OUT / "BSCCM_n158_lymph_errors.csv")


if __name__ == "__main__":
    main()
