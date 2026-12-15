"""Origin: cc (Claude Code, 2026-12-14) - Scorer for N153 (Stage-2 MC-SBL + Cross-Family Calibration), N154 (352px SBL), and N155 (Selective FOV-GAR + HLA-DR Prior).
Strictly inductive throughout: ZERO test-draw statistics are ever used in standardization, calibration, or ensembling.
Outputs: BSCCM_n153_n155_{scores,per_marker,per_lineage,confusion,bootstrap,diversity,plot}.csv
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from bsccm.lineage import gmm_valley_threshold

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
P85 = glob.glob(RES + "/N085-*/n085_score.py")[0]
src = open(P85).read()
src = src[: src.index("SETS = {")]
ns = {}
exec(compile(src, P85, "exec"), ns)
W, Y, M, names, score = ns["W"], ns["Y"], ns["M"], [str(x) for x in ns["names"]], ns["score"]
L0 = ns["L"]
SWAP = {"on": True}


def Lsw(r, d):
    if SWAP["on"] and d == "b01":
        p = f"{W}/runs/n130_{r}_wcls0_b01/eval_preds.npz"
        if os.path.exists(p):
            return np.load(p)
    return L0(r, d)


ns["L"] = Lsw
members, comp = ns["members"], ns["comp"]
pair = lambda pre, d: [
    np.mean([Lsw(f"{pre}_plain_s{s}", d)["P"] for s in (0, 1)], 0),
    comp(f"{pre}_tpfov_s0", f"{pre}_panel_s0", d)[0],
]


def e14(d):
    SWAP["on"] = True
    m, G = members(d)
    mem = dict(m)
    for pre in ("n103_cnxb", "n110_cnxl", "n110_cnxb4"):
        a, b = pair(pre, d)
        mem[pre + "_plain"] = a
        mem[pre + "_comp"] = b
    return mem, G


PLAIN5 = ["n048_v9_base", "cnxs_plain", "n103_cnxb_plain", "n110_cnxl_plain", "n110_cnxb4_plain"]
SINGLE8 = ["CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3"]
S8_IDX = [names.index("single:" + m) for m in SINGLE8]
BS_LIN = [("T", "CD3"), ("B", "CD19"), ("NK", "CD56"), ("Mono", "CD14"), ("Neutro", "CD16"), ("Baso/pDC", "CD123")]
LIN_NAMES = [nm for nm, _ in BS_LIN]
LIN_COLS = [names.index("single:" + mk) for _, mk in BS_LIN]
T = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=False)
SLIDE, FOV, BATCH, HIST_ROW, CLS3 = T["slide"], T["fov"], T["batch"], T["hist_row"], T["cls3"]
HAS_CELL = (M.any(1) | (CLS3 >= 0)) & (HIST_ROW < 0)
PRIOR_PATH = os.path.join(RES, "N155-fov-noise-invariant-cd19-cd56-loss-and-c", "BSCCM_coexp_hladr_only.json")


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def prauc(a, b):
    return float(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def load_run(name):
    p = f"{W}/runs/{name}/eval_preds.npz"
    assert os.path.exists(p), f"missing {p}"
    return np.load(p)


def source_col_stats(d, cols):
    """Strictly inductive source-draw mean & SD for columns in `cols` (never touches test draw)."""
    src_b = 1 if d == "b10" else 0
    tr = np.flatnonzero((BATCH == src_b) & HAS_CELL)
    mu = np.zeros(len(cols), dtype=np.float64)
    sd = np.ones(len(cols), dtype=np.float64)
    for idx_c, j in enumerate(cols):
        v = M[tr, j] & np.isfinite(Y[tr, j])
        mu[idx_c] = float(Y[tr[v], j].mean())
        sd[idx_c] = float(max(Y[tr[v], j].std(), 1e-6))
    return mu, sd


def apply_inductive_hladr_prior(P_test, d, w=0.35):
    """Apply frozen Cleanet HLA-DR-only prior using ONLY source-draw Y[tr] standardization."""
    with open(PRIOR_PATH) as fh:
        spec = json.load(fh)
    mod = spec["models"]["single:HLA-DR"]
    fnames = mod["features"]
    beta = np.asarray(mod["beta"], dtype=np.float64)
    fcols = [names.index(k) for k in fnames]
    j_hla = names.index("single:HLA-DR")
    gcols = [names.index(n) for n in ("grp:CD3/CD19/CD56", "grp:CD16", "single:CD14")]

    # Source-draw-only statistics inside source lymphocytes
    src_b = 1 if d == "b10" else 0
    tr = np.flatnonzero((BATCH == src_b) & HAS_CELL)
    mu_f, sd_f = source_col_stats(d, fcols)
    mu_h, sd_h = source_col_stats(d, [j_hla])
    mu_h, sd_h = float(mu_h[0]), float(sd_h[0])
    # Sanity check no test draw rows in tr
    assert (BATCH[tr] == src_b).all()

    P_out = P_test.copy()
    lym = np.argmax(P_test[:, gcols], axis=1) == 0
    F_z = (P_test[lym][:, fcols] - mu_f[None, :]) / sd_f[None, :]
    hla_z_cur = (P_test[lym, j_hla] - mu_h) / sd_h
    hla_z_prior = F_z @ beta
    P_out[lym, j_hla] = P_test[lym, j_hla] + w * (hla_z_prior - hla_z_cur) * sd_h
    return P_out


def per_marker(P, G):
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j = S8_IDX[j_loc]
        k = M[G, j] & np.isfinite(Y[G, j])
        out[mk] = float(np.corrcoef(P[k, j], Y[G[k], j])[0, 1])
    return out


def within_fov_r(P, G):
    fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j = S8_IDX[j_loc]
        k = M[G, j] & np.isfinite(Y[G, j])
        df = pd.DataFrame({"f": fk[k], "p": P[k, j].astype(np.float64), "y": Y[G[k], j].astype(np.float64)})
        df = df[df.groupby("f")["y"].transform("count") >= 4]
        pc = df["p"] - df.groupby("f")["p"].transform("mean")
        yc = df["y"] - df.groupby("f")["y"].transform("mean")
        out[mk] = float(np.corrcoef(pc, yc)[0, 1])
    return out


def resid_corr_vs(P, Pref, G):
    rs = []
    for j in S8_IDX:
        k = M[G, j] & np.isfinite(Y[G, j])
        rs.append(float(np.corrcoef(P[k, j] - Y[G[k], j], Pref[k, j] - Y[G[k], j])[0, 1]))
    return float(np.mean(rs))


def _cls_stats_mean(cm_b10, cm_b01, ap_b10, ap_b01, bal_b10, bal_b01, pair_b10, pair_b01, sc_b10, sc_b01):
    cm_mean = 0.5 * (cm_b10 + cm_b01)
    col_sums = np.maximum(cm_mean.sum(axis=0), 1e-12)
    prec_vec = np.diag(cm_mean) / col_sums
    rec_vec = np.diag(cm_mean)
    f1_vec = 2.0 * prec_vec * rec_vec / np.maximum(prec_vec + rec_vec, 1e-12)
    ap_m = {k: 0.5 * (ap_b10[k] + ap_b01[k]) for k in LIN_NAMES}
    return dict(
        bal_raw=0.5 * (bal_b10 + bal_b01),
        macro_prec=float(np.mean(prec_vec)),
        macro_f1=float(np.mean(f1_vec)),
        macro_prauc=float(np.mean(list(ap_m.values()))),
        pair_mean=float(np.mean([0.5 * (pair_b10[k] + pair_b01[k]) for k in pair_b10])),
        slide_ctrl=0.5 * (sc_b10 + sc_b01),
        **{f"rec_raw_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"prec_raw_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
    ), cm_mean


def main():
    gates_unc = {}
    preds_P = {"b10": {}, "b01": {}}
    preds_L = {"b10": {}, "b01": {}}
    Gs = {}

    specs = [
        ("n142a", "n142a_mlabel_s{s}_{d}", 3),
        ("n144", "n144_dz2mlp_s{s}_{d}", 3),
        ("n148_cnxb", "n148_cnxb_s{s}_{d}", 3),
        ("n148_cnxl", "n148_cnxl_s{s}_{d}", 3),
        ("n148_cnxs", "n148_cnxs_s{s}_{d}", 2),
        ("n149_s2_cnxb", "n149_s2_cnxb_s{s}_{d}", 3),
        ("n149_s2_cnxl", "n149_s2_cnxl_s{s}_{d}", 1),
        ("n151_sbl", "n151_sbl_s{s}_{d}", 2),
        ("n151_dbl", "n151_dbl_s{s}_{d}", 2),
        ("n151_sbl_mc", "n151_sbl_mc_s{s}_{d}", 2),
        ("n153_s2_sbl", "n153_s2_sbl_s{s}_{d}", 2),
        ("n154_sbl352", "n154_sbl352_s{s}_{d}", 2),
        ("n155_cnxb", "n155_cnxb_gar_coexp_s{s}_{d}", 2),
        ("n156_lymph", "n156_cnxb_lymph_s{s}_{d}", 2),
        ("n157_s2_lymph", "n157_s2_lymph_s{s}_{d}", 2),
    ]

    for d in ("b10", "b01"):
        mem, G = e14(d)
        Gs[d] = G
        pos_u, neg_u = {}, {}
        for nm, mk in BS_LIN:
            j = names.index("single:" + mk)
            s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
            y = Y[G[s], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos_u[nm], neg_u[nm] = s[y > tu], s[y <= tu]
        gates_unc[d] = (pos_u, neg_u)

        preds_P[d]["E14-wcls0"] = np.mean(list(mem.values()), 0)
        preds_P[d]["Plain-5"] = np.mean([mem[k] for k in PLAIN5], 0)

        for tag, tmpl, n_seeds in specs:
            ps, ls = [], []
            for s in range(n_seeds):
                z = load_run(tmpl.format(s=s, d=d))
                assert np.array_equal(z["G"], G)
                nm = f"{tag}_s{s}"
                preds_P[d][nm] = z["P"].astype(np.float64)
                ps.append(z["P"].astype(np.float64))
                if "L" in z:
                    preds_L[d][nm] = z["L"].astype(np.float64)
                    ls.append(z["L"].astype(np.float64))
            if n_seeds > 1:
                preds_P[d][f"{tag}_ens{n_seeds}"] = np.mean(ps, 0)
                if ls:
                    preds_L[d][f"{tag}_ens{n_seeds}"] = np.mean(ls, 0)

        # Baselines
        preds_P[d]["N148-ConvNeXt3"] = np.mean([preds_P[d]["n148_cnxb_ens3"], preds_P[d]["n148_cnxl_ens3"], preds_P[d]["n148_cnxs_ens2"]], 0)
        preds_L[d]["N148-ConvNeXt3"] = np.mean([preds_L[d]["n148_cnxb_ens3"], preds_L[d]["n148_cnxl_ens3"], preds_L[d]["n148_cnxs_ens2"]], 0)

        preds_P[d]["N149-S2-Blend"] = 0.5 * (preds_P[d]["n149_s2_cnxb_ens3"] + preds_P[d]["n149_s2_cnxl_s0"])
        preds_L[d]["N149-S2-Blend"] = 0.5 * (preds_L[d]["n149_s2_cnxb_ens3"] + preds_L[d]["n149_s2_cnxl_s0"])

        preds_P[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["n144_ens3"], preds_P[d]["N148-ConvNeXt3"]], 0)
        preds_L[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["n144_ens3"], preds_L[d]["N148-ConvNeXt3"]], 0)

        sbl224 = preds_P[d]["n151_sbl_ens2"]
        dbl224 = preds_P[d]["n151_dbl_ens2"]
        sbl_s2 = preds_P[d]["n153_s2_sbl_ens2"]
        sbl352 = preds_P[d]["n154_sbl352_ens2"]
        n155_c = preds_P[d]["n155_cnxb_ens2"]
        n157_c = preds_P[d]["n157_s2_lymph_ens2"]

        sbl224_l = preds_L[d]["n151_sbl_ens2"]
        dbl224_l = preds_L[d]["n151_dbl_ens2"]
        sbl_s2_l = preds_L[d]["n153_s2_sbl_ens2"]
        sbl352_l = preds_L[d]["n154_sbl352_ens2"]
        n155_l = preds_L[d]["n155_cnxb_ens2"]
        n157_l = preds_L[d]["n157_s2_lymph_ens2"]

        # N151 reference cross-family baselines
        preds_P[d]["N151 ConvNeXt3 + SBL"] = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + sbl224)
        preds_L[d]["N151 ConvNeXt3 + SBL"] = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + sbl224_l)
        preds_P[d]["N151 Plain-5 + ViTL"] = np.mean([preds_P[d]["Plain-5"], preds_P[d]["N148-ConvNeXt3"], 0.5 * (sbl224 + dbl224)], 0)

        # New ViT-L aggregates (all 4 incl. failed N154 vs Clean3 excluding failed N154)
        preds_P[d]["ViTL-SBL3 (224+S2+352)"] = np.mean([sbl224, sbl_s2, sbl352], 0)
        preds_L[d]["ViTL-SBL3 (224+S2+352)"] = np.mean([sbl224_l, sbl_s2_l, sbl352_l], 0)

        preds_P[d]["ViTL-Clean3 (224+S2MC+DBL)"] = np.mean([sbl224, sbl_s2, dbl224], 0)
        preds_L[d]["ViTL-Clean3 (224+S2MC+DBL)"] = np.mean([sbl224_l, sbl_s2_l, dbl224_l], 0)

        preds_P[d]["ViTL-Clean2 (224+S2MC)"] = 0.5 * (sbl224 + sbl_s2)
        preds_L[d]["ViTL-Clean2 (224+S2MC)"] = 0.5 * (sbl224_l + sbl_s2_l)

        preds_P[d]["ViTL-All4 (SBL3+DBL)"] = np.mean([sbl224, sbl_s2, sbl352, dbl224], 0)
        preds_L[d]["ViTL-All4 (SBL3+DBL)"] = np.mean([sbl224_l, sbl_s2_l, sbl352_l, dbl224_l], 0)

        # ConvNeXt calibrated + N155 (ablation)
        calib_conv_plus_n155_p = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + n155_c)
        calib_conv_plus_n155_l = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + n155_l)
        preds_P[d]["ConvNeXt3 + N155 (50/50 Abl.)"] = calib_conv_plus_n155_p
        preds_L[d]["ConvNeXt3 + N155 (50/50 Abl.)"] = calib_conv_plus_n155_l

        # Pre-registered Cross-Family Ensembles excluding collapsed N155 (ZERO test-draw stats!)
        preds_P[d]["CrossFam-Calib (Conv3 + ViTL-All4)"] = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + preds_P[d]["ViTL-All4 (SBL3+DBL)"])
        preds_L[d]["CrossFam-Calib (Conv3 + ViTL-All4)"] = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + preds_L[d]["ViTL-All4 (SBL3+DBL)"])

        preds_P[d]["CrossFam-Calib (Conv3 + SBL3)"] = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + preds_P[d]["ViTL-SBL3 (224+S2+352)"])
        preds_L[d]["CrossFam-Calib (Conv3 + SBL3)"] = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + preds_L[d]["ViTL-SBL3 (224+S2+352)"])

        preds_P[d]["CrossFam-Calib + N155 (Abl.)"] = 0.5 * (calib_conv_plus_n155_p + preds_P[d]["ViTL-All4 (SBL3+DBL)"])
        preds_L[d]["CrossFam-Calib + N155 (Abl.)"] = 0.5 * (calib_conv_plus_n155_l + preds_L[d]["ViTL-All4 (SBL3+DBL)"])

        # Strictly inductive reg+lin fusion (using ONLY source-draw Y[tr] mean/SD, zero ev stats)
        mu_src, sd_src = source_col_stats(d, LIN_COLS)

        def make_src_reglin(p_mat, l_mat, w_reg=0.25):
            # Convert P[:, LIN_COLS] to source-draw z-units, scale by 3.0 to match L logit scale (~3.0)
            z_src = ((p_mat[:, LIN_COLS] - mu_src[None, :]) / sd_src[None, :]) * 3.0
            return (1.0 - w_reg) * l_mat + w_reg * z_src

        preds_P[d]["CrossFam-Calib [src-reg+lin]"] = preds_P[d]["CrossFam-Calib (Conv3 + ViTL-All4)"]
        preds_L[d]["CrossFam-Calib [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-Calib (Conv3 + ViTL-All4)"],
            preds_L[d]["CrossFam-Calib (Conv3 + ViTL-All4)"],
            w_reg=0.25,
        )

        # Full Cross-Family Super-Ensemble (including N157 Stage-2 Lymph, excluding N155, plus explicit +N155 ablation)
        calib_all_p = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["N148-ConvNeXt3"], preds_P[d]["N149-S2-Blend"], n157_c], 0)
        calib_all_l = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["N148-ConvNeXt3"], preds_L[d]["N149-S2-Blend"], n157_l], 0)
        preds_P[d]["CrossFam-Full (Plain5+Calib+ViTL4)"] = (
            0.35 * preds_P[d]["Plain-5"] + 0.35 * calib_all_p + 0.30 * preds_P[d]["ViTL-All4 (SBL3+DBL)"]
        )
        preds_L[d]["CrossFam-Full (Plain5+Calib+ViTL4)"] = (
            0.70 * calib_all_l + 0.30 * preds_L[d]["ViTL-All4 (SBL3+DBL)"]
        )

        # Equal 50/50 Calibrated ConvNeXt (+N157) + Hematology ViT-L4
        calib_conv157_p = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + n157_c)
        calib_conv157_l = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + n157_l)
        preds_P[d]["CrossFam-Calib+N157 (Conv+N157 + ViTL4)"] = 0.5 * (calib_conv157_p + preds_P[d]["ViTL-All4 (SBL3+DBL)"])
        preds_L[d]["CrossFam-Calib+N157 (Conv+N157 + ViTL4)"] = 0.5 * (calib_conv157_l + preds_L[d]["ViTL-All4 (SBL3+DBL)"])

        calib_with155_p = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["N148-ConvNeXt3"], preds_P[d]["N149-S2-Blend"], n155_c], 0)
        calib_with155_l = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["N148-ConvNeXt3"], preds_L[d]["N149-S2-Blend"], n155_l], 0)
        preds_P[d]["CrossFam-Full + N155 (Abl.)"] = (
            0.35 * preds_P[d]["Plain-5"] + 0.35 * calib_with155_p + 0.30 * preds_P[d]["ViTL-All4 (SBL3+DBL)"]
        )
        preds_L[d]["CrossFam-Full + N155 (Abl.)"] = (
            0.70 * calib_with155_l + 0.30 * preds_L[d]["ViTL-All4 (SBL3+DBL)"]
        )

        preds_P[d]["CrossFam-Full [src-reg+lin]"] = preds_P[d]["CrossFam-Full (Plain5+Calib+ViTL4)"]
        preds_L[d]["CrossFam-Full [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-Full (Plain5+Calib+ViTL4)"],
            preds_L[d]["CrossFam-Full (Plain5+Calib+ViTL4)"],
            w_reg=0.25,
        )

        # Pre-registered Cross-Family Clean Super-Ensemble (excluding killed N154 & N155, ZERO test-draw stats!)
        preds_P[d]["CrossFam-Clean50 (Conv3+N157 + SBL2)"] = 0.5 * (calib_conv157_p + preds_P[d]["ViTL-Clean2 (224+S2MC)"])
        preds_L[d]["CrossFam-Clean50 (Conv3+N157 + SBL2)"] = 0.5 * (calib_conv157_l + preds_L[d]["ViTL-Clean2 (224+S2MC)"])
        preds_P[d]["CrossFam-Clean50 [src-reg+lin]"] = preds_P[d]["CrossFam-Clean50 (Conv3+N157 + SBL2)"]
        preds_L[d]["CrossFam-Clean50 [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-Clean50 (Conv3+N157 + SBL2)"],
            preds_L[d]["CrossFam-Clean50 (Conv3+N157 + SBL2)"],
            w_reg=0.25,
        )

        preds_P[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"] = (
            0.35 * preds_P[d]["Plain-5"] + 0.35 * calib_all_p + 0.30 * preds_P[d]["ViTL-Clean3 (224+S2MC+DBL)"]
        )
        preds_L[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"] = (
            0.70 * calib_all_l + 0.30 * preds_L[d]["ViTL-Clean3 (224+S2MC+DBL)"]
        )
        preds_P[d]["CrossFam-CleanFull [src-reg+lin]"] = preds_P[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"]
        preds_L[d]["CrossFam-CleanFull [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"],
            preds_L[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"],
            w_reg=0.25,
        )
        preds_P[d]["CrossFam-CleanFull + Cleanet HLADR"] = apply_inductive_hladr_prior(
            preds_P[d]["CrossFam-CleanFull (Plain5+Calib157+ViTL3)"], d, w=0.35
        )
        preds_L[d]["CrossFam-CleanFull + Cleanet HLADR"] = preds_L[d]["CrossFam-CleanFull [src-reg+lin]"]

        # Strictly inductive Cleanet HLA-DR Prior extension (zero test-draw stats)
        preds_P[d]["CrossFam-Full + Cleanet HLADR (w=0.35)"] = apply_inductive_hladr_prior(
            preds_P[d]["CrossFam-Full (Plain5+Calib+ViTL4)"], d, w=0.35
        )
        preds_L[d]["CrossFam-Full + Cleanet HLADR (w=0.35)"] = preds_L[d]["CrossFam-Full [src-reg+lin]"]

    def eval_lineage_scores(score6_d):
        cm_norm, ap_d, bal_d, pair_d, sc_d = {}, {}, {}, {}, {}
        for d in ("b10", "b01"):
            S = score6_d[d]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)   # ONLY used for pairwise AUROC scalar difference diagnostic; argmax(S) uses raw S!
            pos, neg = gates_unc[d]
            ap_d[d] = {nm: prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
            pr, scs = {}, []
            for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
                diff = Z[:, i] - Z[:, j]
                pr[f"{na}_vs_{nb}"] = auc(diff[pos[na]], diff[pos[nb]])
                scs.append(abs(auc(diff[np.r_[pos[na], neg[na]]], diff[np.r_[pos[nb], neg[nb]]]) - 0.5))
            pair_d[d] = pr
            sc_d[d] = float(np.mean(scs))
            y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
            idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
            y_pred = np.argmax(S[idx_all], axis=1)
            bal_d[d] = float(balanced_accuracy_score(y_true, y_pred))
            cm_norm[d] = confusion_matrix(y_true, y_pred, labels=list(range(6)), normalize="true")
        return _cls_stats_mean(
            cm_norm["b10"], cm_norm["b01"], ap_d["b10"], ap_d["b01"],
            bal_d["b10"], bal_d["b01"], pair_d["b10"], pair_d["b01"], sc_d["b10"], sc_d["b01"],
        )

    rows, cm_rows, lin_rows = [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        rc_e14 = 0.5 * (resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["E14-wcls0"], Gs["b10"]) + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["E14-wcls0"], Gs["b01"]))
        rc_n148 = 0.5 * (resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["N148-ConvNeXt3"], Gs["b10"]) + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["N148-ConvNeXt3"], Gs["b01"]))
        rc_cnxb = 0.5 * (resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["n148_cnxb_ens3"], Gs["b10"]) + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["n148_cnxb_ens3"], Gs["b01"]))
        # Do not duplicate [reg] if the arm name already tags [src-reg+lin] or +Cleanet
        if "[src-reg+lin]" in arm or "Cleanet HLADR" in arm:
            to_eval = [("lin", {d: preds_L[d][arm] for d in ("b10", "b01")})]
        else:
            to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
            if arm in preds_L["b10"]:
                to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        for hk, sc_d in to_eval:
            lstat, cm_m = eval_lineage_scores(sc_d)
            label = f"{arm} [{hk}]" if (hk != "reg" and "[src-reg+lin]" not in arm and "Cleanet" not in arm) else arm
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(dict(arm=label, base_arm=arm, head=hk, lineage=na, recall=lstat[f"rec_raw_{na}"], precision=lstat[f"prec_raw_{na}"], ap=lstat[f"ap_{na}"]))
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=label, head=hk, true=na, pred=nb, recall=float(cm_m[i, j])))
            rows.append(dict(
                arm=label, base_arm=arm, head=hk,
                GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                wf_mean8=float(np.mean(list(wfm.values()))),
                resid_E14=rc_e14, resid_N148=rc_n148, resid_ConvNeXtB=rc_cnxb,
                CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                b10_CD19=pm10["CD19"], b01_CD19=pm01["CD19"],
                b10_HLADR=pm10["HLA-DR"], b01_HLADR=pm01["HLA-DR"],
                b10_CD123=pm10["CD123"], b01_CD123=pm01["CD123"],
                **lstat,
            ))

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n153_n155_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n153_n155_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n153_n155_per_lineage.csv"), index=False)

    # Diversity matrix
    fams = [
        ("n148_cnxb_ens3", "ConvNeXt-B"),
        ("n148_cnxl_ens3", "ConvNeXt-L"),
        ("n155_cnxb_ens2", "ConvNeXt-B (GAR+Prior)"),
        ("n151_dbl_ens2", "DinoBloom-L"),
        ("n151_sbl_ens2", "SuperBloom-L 224"),
        ("n153_s2_sbl_ens2", "SuperBloom-L S2-MC"),
        ("n154_sbl352_ens2", "SuperBloom-L 352"),
        ("n157_s2_lymph_ens2", "ConvNeXt-B Lymph S2"),
    ]
    div_rows = []
    for k1, l1 in fams:
        for k2, l2 in fams:
            r = 0.5 * (resid_corr_vs(preds_P["b10"][k1], preds_P["b10"][k2], Gs["b10"]) + resid_corr_vs(preds_P["b01"][k1], preds_P["b01"][k2], Gs["b01"]))
            div_rows.append(dict(fam_a=l1, fam_b=l2, resid_r=r))
    pd.DataFrame(div_rows).to_csv(os.path.join(HERE, "BSCCM_n153_n155_diversity.csv"), index=False)

    # Paired 2,000-FOV cluster bootstrap CIs for key comparisons
    rng = np.random.default_rng(153)
    fov_groups = {}
    for d in ("b10", "b01"):
        G = Gs[d]
        fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
        _, inv = np.unique(fk, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        fov_groups[d] = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)

    # Pre-index lineage gate membership per cell
    cell_lin_label = {}
    for d in ("b10", "b01"):
        lbl = np.full(len(Gs[d]), -1, dtype=np.int64)
        pos, neg = gates_unc[d]
        for i, nm in enumerate(LIN_NAMES):
            lbl[pos[nm]] = i
        cell_lin_label[d] = lbl

    pairs = [
        ("n153_s2_sbl_ens2", "lin", "n151_sbl_mc_ens2", "lin", "N153 S2-MC-SBL vs N151 MC-SBL"),
        ("n154_sbl352_ens2", "lin", "n151_sbl_ens2", "lin", "N154 SBL-352 vs N151 SBL-224"),
        ("n155_cnxb_ens2", "lin", "n148_cnxb_ens3", "lin", "N155 GAR+Prior vs N148 ConvNeXt-B"),
        ("n157_s2_lymph_ens2", "lin", "n156_lymph_ens2", "lin", "N157 S2-Lymph vs N156 S1-Lymph"),
        ("n157_s2_lymph_ens2", "lin", "n148_cnxb_ens3", "lin", "N157 S2-Lymph vs N148 ConvNeXt-B"),
        ("CrossFam-Calib [src-reg+lin]", "lin", "N148-ConvNeXt3", "lin", "CrossFam-Calib [src] vs N148 ConvNeXt3"),
        ("CrossFam-Full (Plain5+Calib+ViTL4)", "lin", "N151 ConvNeXt3 + SBL", "lin", "CrossFam-Full vs N151 ConvNeXt3+SBL"),
        ("CrossFam-Full [src-reg+lin]", "lin", "N148-ConvNeXt3", "lin", "CrossFam-Full [src] vs N148 ConvNeXt3"),
        ("CrossFam-Full [src-reg+lin]", "lin", "n142a_ens3", "lin", "CrossFam-Full [src] vs N142-A"),
        ("CrossFam-Clean50 (Conv3+N157 + SBL2)", "lin", "N148-ConvNeXt3", "lin", "CrossFam-Clean50 vs N148 ConvNeXt3"),
        ("CrossFam-CleanFull + Cleanet HLADR", "lin", "E14-wcls0", "reg", "CrossFam-CleanFull+Prior vs E14-wcls0"),
        ("CrossFam-CleanFull [src-reg+lin]", "lin", "N148-ConvNeXt3", "lin", "CrossFam-CleanFull [src] vs N148 ConvNeXt3"),
    ]
    boot_rows = []
    n_boot = 2000
    for arm_a, hk_a, arm_b, hk_b, comp_nm in pairs:
        deltas = {k: [] for k in ("min8", "mean8", "CD19", "HLADR", "CD123", "bal_raw")}
        for _ in range(n_boot):
            pm_a_d, pm_b_d = {m: 0.0 for m in SINGLE8}, {m: 0.0 for m in SINGLE8}
            bal_a_d, bal_b_d = 0.0, 0.0
            for d in ("b10", "b01"):
                grps = fov_groups[d]
                pick = rng.integers(0, len(grps), size=len(grps))
                sub = np.concatenate([grps[i] for i in pick])
                g_sub = Gs[d][sub]
                Pa = preds_P[d][arm_a][sub]
                Pb = preds_P[d][arm_b][sub]
                for j_loc, mk in enumerate(SINGLE8):
                    j = S8_IDX[j_loc]
                    k = M[g_sub, j] & np.isfinite(Y[g_sub, j])
                    yk = Y[g_sub[k], j]
                    pm_a_d[mk] += 0.5 * float(np.corrcoef(Pa[k, j], yk)[0, 1])
                    pm_b_d[mk] += 0.5 * float(np.corrcoef(Pb[k, j], yk)[0, 1])
                La = preds_L[d][arm_a][sub] if hk_a == "lin" else Pa[:, LIN_COLS]
                Lb = preds_L[d][arm_b][sub] if hk_b == "lin" else Pb[:, LIN_COLS]
                yt = cell_lin_label[d][sub]
                ok = yt >= 0
                bal_a_d += 0.5 * float(balanced_accuracy_score(yt[ok], np.argmax(La[ok], 1)))
                bal_b_d += 0.5 * float(balanced_accuracy_score(yt[ok], np.argmax(Lb[ok], 1)))
            deltas["min8"].append(min(pm_a_d.values()) - min(pm_b_d.values()))
            deltas["mean8"].append(float(np.mean(list(pm_a_d.values()))) - float(np.mean(list(pm_b_d.values()))))
            deltas["CD19"].append(pm_a_d["CD19"] - pm_b_d["CD19"])
            deltas["HLADR"].append(pm_a_d["HLA-DR"] - pm_b_d["HLA-DR"])
            deltas["CD123"].append(pm_a_d["CD123"] - pm_b_d["CD123"])
            deltas["bal_raw"].append(bal_a_d - bal_b_d)
        for metric, arr in deltas.items():
            a = np.asarray(arr)
            boot_rows.append(dict(
                comparison=comp_nm, metric=metric,
                delta_mean=float(a.mean()),
                ci_lo=float(np.quantile(a, 0.025)),
                ci_hi=float(np.quantile(a, 0.975)),
                p_gt_0=float((a > 0).mean()),
            ))
    bdf = pd.DataFrame(boot_rows)
    bdf.to_csv(os.path.join(HERE, "BSCCM_n153_n155_bootstrap.csv"), index=False)

    # Seed plot CSV for plot-compare compatibility
    plot_rows = []
    for grp_lbl, tmpl, hk, n_s in [
        ("n148_cnxb_lin", "n148_cnxb_s{s}", "lin", 3),
        ("n151_sbl_lin", "n151_sbl_s{s}", "lin", 2),
        ("n153_s2_sbl_lin", "n153_s2_sbl_s{s}", "lin", 2),
        ("n154_sbl352_lin", "n154_sbl352_s{s}", "lin", 2),
        ("n155_cnxb_lin", "n155_cnxb_s{s}", "lin", 2),
        ("n157_s2_lymph_lin", "n157_s2_lymph_s{s}", "lin", 2),
    ]:
        for s in range(n_s):
            k = f"{tmpl.format(s=s)} [{hk}]"
            plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[k, "min8"])))
    pd.DataFrame(plot_rows).to_csv(os.path.join(HERE, "BSCCM_n153_n155_plot.csv"), index=False)

    show = ["min8", "mean8", "GOAL", "CD19", "HLADR", "CD56", "CD123", "bal_raw", "macro_prec", "macro_prauc", "slide_ctrl", "resid_ConvNeXtB"]
    print("=== BSCCM N153-N155 SCORES ===")
    print(df[show].round(4).to_string())
    print("\n=== PAIRED 2000-FOV BOOTSTRAP DELTAS ===")
    print(bdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
