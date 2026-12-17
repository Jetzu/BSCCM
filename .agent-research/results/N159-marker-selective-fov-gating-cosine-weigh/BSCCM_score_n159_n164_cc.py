"""Origin: cc (Claude Code, 2026-12-17) - Comprehensive strictly-inductive scorer for N159-N164.
Zero test-draw statistics are ever used for standardization, calibration, thresholding, or ensembling.
Outputs:
  - N159-*/BSCCM_n159_n164_{scores,confusion,per_lineage,bootstrap,external,diversity}.csv
  - Per-item BSCCM_n{159..164}_plot.csv inside each item's results folder for plot-compare / effect.sh.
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

    mu_f, sd_f = source_col_stats(d, fcols)
    mu_h, sd_h = source_col_stats(d, [j_hla])
    mu_h, sd_h = float(mu_h[0]), float(sd_h[0])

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


def _eval_gates(score6_d, gate_dict, prefix=""):
    cm_norm, ap_d, bal_d, bal3_d, pair_d, sc_d = {}, {}, {}, {}, {}, {}
    for d in ("b10", "b01"):
        S = score6_d[d]
        Z = (S - S.mean(0)) / (S.std(0) + 1e-9)  # ONLY used for pairwise AUROC ranking diagnostics
        pos, neg = gate_dict[d]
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
        m3 = y_true < 3
        bal3_d[d] = float(balanced_accuracy_score(y_true[m3], np.argmax(S[idx_all][m3, :3], axis=1)))
        cm_norm[d] = confusion_matrix(y_true, y_pred, labels=list(range(6)), normalize="true")

    cm_mean = 0.5 * (cm_norm["b10"] + cm_norm["b01"])
    col_sums = np.maximum(cm_mean.sum(axis=0), 1e-12)
    prec_vec = np.diag(cm_mean) / col_sums
    rec_vec = np.diag(cm_mean)
    f1_vec = 2.0 * prec_vec * rec_vec / np.maximum(prec_vec + rec_vec, 1e-12)
    ap_m = {k: 0.5 * (ap_d["b10"][k] + ap_d["b01"][k]) for k in LIN_NAMES}
    stat = {
        f"{prefix}bal": 0.5 * (bal_d["b10"] + bal_d["b01"]),
        f"{prefix}bal3": 0.5 * (bal3_d["b10"] + bal3_d["b01"]),
        f"{prefix}macro_prec": float(np.mean(prec_vec)),
        f"{prefix}macro_f1": float(np.mean(f1_vec)),
        f"{prefix}macro_prauc": float(np.mean(list(ap_m.values()))),
        f"{prefix}pair_T_B": 0.5 * (pair_d["b10"]["T_vs_B"] + pair_d["b01"]["T_vs_B"]),
        f"{prefix}pair_T_NK": 0.5 * (pair_d["b10"]["T_vs_NK"] + pair_d["b01"]["T_vs_NK"]),
        f"{prefix}pair_B_NK": 0.5 * (pair_d["b10"]["B_vs_NK"] + pair_d["b01"]["B_vs_NK"]),
        f"{prefix}pair_mean": float(np.mean([0.5 * (pair_d["b10"][k] + pair_d["b01"][k]) for k in pair_d["b10"]])),
        f"{prefix}slide_ctrl": 0.5 * (sc_d["b10"] + sc_d["b01"]),
        f"{prefix}b10_B": float(cm_norm["b10"][1, 1]),
        f"{prefix}b01_B": float(cm_norm["b01"][1, 1]),
        f"{prefix}b10_NK": float(cm_norm["b10"][2, 2]),
        f"{prefix}b01_NK": float(cm_norm["b01"][2, 2]),
        **{f"{prefix}rec_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"{prefix}prec_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"{prefix}ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
    }
    return stat, cm_mean


def score_external_heldout():
    runs_s1 = [
        ("N156 ConvNeXt-B S1 (old)", "n156_cnxb_lymph", 2),
        ("N159 ConvNeXt-B S1", "n159_s1_cnxb", 2),
        ("N160 DualZoom-Hier S1", "n160_s1_dz_hier", 2),
        ("N161 SuperBloom-L S1", "n161_s1_sbl_lymph", 2),
        ("N162 ConvNeXt-L S1", "n162_s1_cnxl", 2),
        ("N163 DinoBloom-L S1", "n163_s1_dbl_lymph", 2),
        ("N164 ConvNeXt-B (5c) S1", "n164_s1_cnxb", 2),
    ]
    rows = []
    for lbl, pre, n_s in runs_s1:
        r = {"model": lbl, "prefix": pre}
        for fn, tag, is_cls in [
            ("eval_ifc.npz", "SBIAD452_r9", False),
            ("eval_ifc_lin.npz", "SBIAD452_5lin", True),
            ("eval_cleanet.npz", "Cleanet_r7", False),
            ("eval_cleanet_lin.npz", "Cleanet_5lin", True),
            ("eval_lymphomnist.npz", "LymphoMNIST_TB", True),
            ("eval_bbbc045.npz", "BBBC045_4lin", True),
        ]:
            vals, aps = [], []
            for s in range(n_s):
                for d in ("b10", "b01"):
                    fp = f"{W}/runs/{pre}_s{s}_{d}/{fn}"
                    if not os.path.exists(fp):
                        continue
                    z = np.load(fp)
                    if not is_cls:
                        P, Yy, Mm = z["P"].astype(np.float64), z["Y"].astype(np.float64), z["M"]
                        rs = [np.corrcoef(P[Mm[:, j] & np.isfinite(Yy[:, j]), j], Yy[Mm[:, j] & np.isfinite(Yy[:, j]), j])[0, 1] for j in range(Yy.shape[1])]
                        vals.append(float(np.mean(rs)))
                    else:
                        if "active_cols" in z:
                            cols = z["active_cols"]
                        elif fn == "eval_ifc_lin.npz":
                            cols = np.array([0, 1, 2, 3, 4], dtype=np.int64)
                        else:
                            continue
                        Yy = z["Y_lin"] if "Y_lin" in z else z["Y"]
                        v = Yy >= 0
                        L = z["L_lin"][v][:, cols]
                        lut = {int(c): i for i, c in enumerate(cols)}
                        yt = np.array([lut[int(x)] for x in Yy[v]])
                        vals.append(float(balanced_accuracy_score(yt, np.argmax(L, axis=1))))
                        if len(cols) == 2:
                            aps.append(float(average_precision_score(yt == 1, L[:, 1] - L[:, 0])))
            if vals:
                r[tag] = float(np.mean(vals))
            if aps:
                r[f"{tag}_prauc"] = float(np.mean(aps))
        rows.append(r)
    ext_df = pd.DataFrame(rows)
    ext_df.to_csv(os.path.join(HERE, "BSCCM_n159_n164_external.csv"), index=False)
    return ext_df


def main():
    gates_global, gates_clean = {}, {}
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
        ("n153_s2_sbl", "n153_s2_sbl_s{s}_{d}", 2),
        ("n157_lymph", "n157_s2_lymph_s{s}_{d}", 2),
        ("n159_s1_cnxb", "n159_s1_cnxb_s{s}_{d}", 2),
        ("n159_s2_cnxb", "n159_s2_cnxb_s{s}_{d}", 2),
        ("n160_s1_dz", "n160_s1_dz_hier_s{s}_{d}", 2),
        ("n160_s2_dz", "n160_s2_dz_hier_s{s}_{d}", 2),
        ("n161_s1_sbl", "n161_s1_sbl_lymph_s{s}_{d}", 2),
        ("n161_s2_sbl", "n161_s2_sbl_lymph_s{s}_{d}", 2),
        ("n162_s1_cnxl", "n162_s1_cnxl_s{s}_{d}", 2),
        ("n162_s2_cnxl", "n162_s2_cnxl_s{s}_{d}", 2),
        ("n163_s1_dbl", "n163_s1_dbl_lymph_s{s}_{d}", 2),
        ("n163_s2_dbl", "n163_s2_dbl_lymph_s{s}_{d}", 2),
        ("n164_s1_cnxb", "n164_s1_cnxb_s{s}_{d}", 2),
        ("n164_s2_cnxb", "n164_s2_cnxb_s{s}_{d}", 2),
    ]

    for d in ("b10", "b01"):
        mem, G = e14(d)
        Gs[d] = G
        fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
        pos_u, neg_u, pos_c, neg_c = {}, {}, {}, {}
        for nm, mk in BS_LIN:
            j = names.index("single:" + mk)
            s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
            y = Y[G[s], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos_u[nm], neg_u[nm] = s[y > tu], s[y <= tu]
            if mk in ("CD14", "CD16"):
                pos_c[nm], neg_c[nm] = pos_u[nm], neg_u[nm]
            else:
                df = pd.DataFrame({"f": fk[s], "y": y})
                med = df.groupby("f")["y"].transform("median").to_numpy()
                cnt = df.groupby("f")["y"].transform("count").to_numpy()
                yw = y - med
                tw = gmm_valley_threshold(yw[cnt >= 3], apply_mad_guard=True, seed=0)
                pos_c[nm] = s[(y > tu) & (cnt >= 3) & (yw > tw)]
                neg_c[nm] = s[(y <= tu) & ((cnt < 3) | (yw <= tw))]
        gates_global[d] = (pos_u, neg_u)
        gates_clean[d] = (pos_c, neg_c)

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

        def avg_PL(keys):
            return np.mean([preds_P[d][k] for k in keys], 0), np.mean([preds_L[d][k] for k in keys], 0)

        def wavg_PL(pairs):
            ws = sum(w for _, w in pairs)
            return sum(w * preds_P[d][k] for k, w in pairs) / ws, sum(w * preds_L[d][k] for k, w in pairs) / ws

        preds_P[d]["N148-ConvNeXt3"], preds_L[d]["N148-ConvNeXt3"] = avg_PL(["n148_cnxb_ens3", "n148_cnxl_ens3", "n148_cnxs_ens2"])
        preds_P[d]["N149-S2-Blend"], preds_L[d]["N149-S2-Blend"] = avg_PL(["n149_s2_cnxb_ens3", "n149_s2_cnxl_s0"])
        preds_P[d]["ViTL-SBL2 (N151+N153)"], preds_L[d]["ViTL-SBL2 (N151+N153)"] = avg_PL(["n151_sbl_ens2", "n153_s2_sbl_ens2"])
        preds_P[d]["ViTL-Clean3 (SBL2+DBL)"], preds_L[d]["ViTL-Clean3 (SBL2+DBL)"] = avg_PL(["n151_sbl_ens2", "n153_s2_sbl_ens2", "n151_dbl_ens2"])

        mu_src, sd_src = source_col_stats(d, LIN_COLS)

        def make_src_reglin(p_mat, l_mat, w_reg=0.25):
            z_src = ((p_mat[:, LIN_COLS] - mu_src[None, :]) / sd_src[None, :]) * 3.0
            return (1.0 - w_reg) * l_mat + w_reg * z_src

        # Prior best baselines
        calib_conv157_p, calib_conv157_l = avg_PL(["N148-ConvNeXt3", "n157_lymph_ens2"])
        preds_P[d]["CrossFam-Clean50 [src-reg+lin]"] = 0.5 * (calib_conv157_p + preds_P[d]["ViTL-SBL2 (N151+N153)"])
        preds_L[d]["CrossFam-Clean50 [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-Clean50 [src-reg+lin]"],
            0.5 * (calib_conv157_l + preds_L[d]["ViTL-SBL2 (N151+N153)"]),
        )
        calib_all_p = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["N148-ConvNeXt3"], preds_P[d]["N149-S2-Blend"], preds_P[d]["n157_lymph_ens2"]], 0)
        calib_all_l = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["N148-ConvNeXt3"], preds_L[d]["N149-S2-Blend"], preds_L[d]["n157_lymph_ens2"]], 0)
        preds_P[d]["CrossFam-CleanFull + Cleanet HLADR"] = apply_inductive_hladr_prior(
            0.35 * preds_P[d]["Plain-5"] + 0.35 * calib_all_p + 0.30 * preds_P[d]["ViTL-Clean3 (SBL2+DBL)"], d, w=0.35
        )
        preds_L[d]["CrossFam-CleanFull + Cleanet HLADR"] = make_src_reglin(
            preds_P[d]["CrossFam-CleanFull + Cleanet HLADR"],
            0.70 * calib_all_l + 0.30 * preds_L[d]["ViTL-Clean3 (SBL2+DBL)"],
        )

        # New sub-ensembles & 4-Architecture Cross-Family Lymphocyte Super-Ensembles (Stage-2!)
        preds_P[d]["Bayes5c-Conv2 (N162+N164)"], preds_L[d]["Bayes5c-Conv2 (N162+N164)"] = avg_PL(["n162_s2_cnxl_ens2", "n164_s2_cnxb_ens2"])
        preds_P[d]["Lymph-Conv3 (N159+N162+N164)"], preds_L[d]["Lymph-Conv3 (N159+N162+N164)"] = avg_PL(["n159_s2_cnxb_ens2", "n162_s2_cnxl_ens2", "n164_s2_cnxb_ens2"])
        preds_P[d]["Lymph-ViT2 (N161 SBL + N163 DBL)"], preds_L[d]["Lymph-ViT2 (N161 SBL + N163 DBL)"] = avg_PL(["n161_s2_sbl_ens2", "n163_s2_dbl_ens2"])
        preds_P[d]["ViTL-NewOld4 (151+153+161+163)"], preds_L[d]["ViTL-NewOld4 (151+153+161+163)"] = avg_PL(
            ["n151_sbl_ens2", "n153_s2_sbl_ens2", "n161_s2_sbl_ens2", "n163_s2_dbl_ens2"]
        )

        preds_P[d]["Bayes5c-3Arch (N162+N163+N164)"], preds_L[d]["Bayes5c-3Arch (N162+N163+N164)"] = avg_PL(
            ["Bayes5c-Conv2 (N162+N164)", "n163_s2_dbl_ens2"]
        )
        preds_P[d]["N159 + SBL2 (50/50)"], preds_L[d]["N159 + SBL2 (50/50)"] = avg_PL(["n159_s2_cnxb_ens2", "ViTL-SBL2 (N151+N153)"])
        preds_P[d]["N159 + N163-DBL (50/50)"], preds_L[d]["N159 + N163-DBL (50/50)"] = avg_PL(["n159_s2_cnxb_ens2", "n163_s2_dbl_ens2"])
        preds_P[d]["N159 + N161+N163 (50/50)"], preds_L[d]["N159 + N161+N163 (50/50)"] = avg_PL(["n159_s2_cnxb_ens2", "Lymph-ViT2 (N161 SBL + N163 DBL)"])
        preds_P[d]["N159 + N163 + SBL2 (50/25/25)"], preds_L[d]["N159 + N163 + SBL2 (50/25/25)"] = wavg_PL(
            [("n159_s2_cnxb_ens2", 0.50), ("n163_s2_dbl_ens2", 0.25), ("ViTL-SBL2 (N151+N153)", 0.25)]
        )
        preds_P[d]["N159+148 + SBL2 (50/50)"], preds_L[d]["N159+148 + SBL2 (50/50)"] = wavg_PL(
            [("n159_s2_cnxb_ens2", 0.25), ("N148-ConvNeXt3", 0.25), ("ViTL-SBL2 (N151+N153)", 0.50)]
        )
        preds_P[d]["Lymph-4Arch (159+162+164 + 161+163)"], preds_L[d]["Lymph-4Arch (159+162+164 + 161+163)"] = avg_PL(
            ["Lymph-Conv3 (N159+N162+N164)", "Lymph-ViT2 (N161 SBL + N163 DBL)"]
        )
        preds_P[d]["Lymph-4Arch+SBL (159+162+164 + ViTL4)"], preds_L[d]["Lymph-4Arch+SBL (159+162+164 + ViTL4)"] = avg_PL(
            ["Lymph-Conv3 (N159+N162+N164)", "ViTL-NewOld4 (151+153+161+163)"]
        )
        preds_P[d]["Lymph-4Arch+SBL [src-reg+lin]"] = preds_P[d]["Lymph-4Arch+SBL (159+162+164 + ViTL4)"]
        preds_L[d]["Lymph-4Arch+SBL [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["Lymph-4Arch+SBL (159+162+164 + ViTL4)"],
            preds_L[d]["Lymph-4Arch+SBL (159+162+164 + ViTL4)"],
            w_reg=0.25,
        )

        # Full Cross-Family Super-Ensemble (Alignment + Lymphocytes + Cleanet HLA-DR prior)
        conv_full_p, conv_full_l = wavg_PL([("n159_s2_cnxb_ens2", 0.35), ("N148-ConvNeXt3", 0.35), ("Bayes5c-Conv2 (N162+N164)", 0.30)])
        vit_full_p, vit_full_l = wavg_PL([("ViTL-SBL2 (N151+N153)", 0.50), ("Lymph-ViT2 (N161 SBL + N163 DBL)", 0.50)])
        preds_P[d]["CrossFam-4Arch-Full (Conv+ViT)"] = 0.5 * (conv_full_p + vit_full_p)
        preds_L[d]["CrossFam-4Arch-Full (Conv+ViT)"] = 0.5 * (conv_full_l + vit_full_l)
        preds_P[d]["CrossFam-4Arch-Full [src-reg+lin]"] = preds_P[d]["CrossFam-4Arch-Full (Conv+ViT)"]
        preds_L[d]["CrossFam-4Arch-Full [src-reg+lin]"] = make_src_reglin(
            preds_P[d]["CrossFam-4Arch-Full (Conv+ViT)"],
            preds_L[d]["CrossFam-4Arch-Full (Conv+ViT)"],
            w_reg=0.25,
        )
        preds_P[d]["CrossFam-All6 + Cleanet HLADR"] = apply_inductive_hladr_prior(
            0.25 * preds_P[d]["Plain-5"] + 0.40 * conv_full_p + 0.35 * vit_full_p, d, w=0.35
        )
        preds_L[d]["CrossFam-All6 + Cleanet HLADR"] = make_src_reglin(
            preds_P[d]["CrossFam-All6 + Cleanet HLADR"],
            0.50 * conv_full_l + 0.50 * vit_full_l,
            w_reg=0.20,
        )

    rows, cm_rows, lin_rows = [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        rc_cnxb = 0.5 * (
            resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["n148_cnxb_ens3"], Gs["b10"])
            + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["n148_cnxb_ens3"], Gs["b01"])
        )
        if "[src-reg+lin]" in arm or "Cleanet HLADR" in arm:
            to_eval = [("lin", {d: preds_L[d][arm] for d in ("b10", "b01")})]
        elif arm == "E14-wcls0" or arm == "Plain-5":
            to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        else:
            to_eval = []
            if arm in preds_L["b10"]:
                to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
            else:
                to_eval.append(("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")}))
        for hk, sc_d in to_eval:
            st_raw, cm_raw = _eval_gates(sc_d, gates_global, prefix="")
            st_cln, cm_cln = _eval_gates(sc_d, gates_clean, prefix="clean_")
            label = f"{arm} [{hk}]" if ("[" not in arm and "Cleanet" not in arm and arm not in ("E14-wcls0", "Plain-5")) else arm
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(
                    dict(
                        arm=label, head=hk, lineage=na,
                        rec_raw=st_raw[f"rec_{na}"], prec_raw=st_raw[f"prec_{na}"], ap_raw=st_raw[f"ap_{na}"],
                        rec_clean=st_cln[f"clean_rec_{na}"], prec_clean=st_cln[f"clean_prec_{na}"], ap_clean=st_cln[f"clean_ap_{na}"],
                    )
                )
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=label, gate="global", true=na, pred=nb, recall=float(cm_raw[i, j])))
                    cm_rows.append(dict(arm=label, gate="clean_fov", true=na, pred=nb, recall=float(cm_cln[i, j])))
            rows.append(
                dict(
                    arm=label, base_arm=arm, head=hk,
                    GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                    wf_mean8=float(np.mean(list(wfm.values()))), resid_ConvNeXtB=rc_cnxb,
                    CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                    CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                    **st_raw, **st_cln,
                )
            )

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n159_n164_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n159_n164_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n159_n164_per_lineage.csv"), index=False)

    # Diversity matrix across all Stage-2 families
    fams = [
        ("n148_cnxb_ens3", "N148 ConvNeXt-B"),
        ("n157_lymph_ens2", "N157 ConvNeXt-B Lymph"),
        ("n159_s2_cnxb_ens2", "N159 ConvNeXt-B FOV-Cos"),
        ("n164_s2_cnxb_ens2", "N164 ConvNeXt-B Bayes5c"),
        ("n162_s2_cnxl_ens2", "N162 ConvNeXt-L Bayes5c"),
        ("n160_s2_dz_ens2", "N160 ConvNeXt-B DZ-Hier"),
        ("n151_sbl_ens2", "N151 SuperBloom-L"),
        ("n161_s2_sbl_ens2", "N161 SuperBloom-L Lymph"),
        ("n163_s2_dbl_ens2", "N163 DinoBloom-L Lymph"),
    ]
    div_rows = []
    for k1, l1 in fams:
        for k2, l2 in fams:
            r = 0.5 * (resid_corr_vs(preds_P["b10"][k1], preds_P["b10"][k2], Gs["b10"]) + resid_corr_vs(preds_P["b01"][k1], preds_P["b01"][k2], Gs["b01"]))
            div_rows.append(dict(fam_a=l1, fam_b=l2, resid_r=r))
    pd.DataFrame(div_rows).to_csv(os.path.join(HERE, "BSCCM_n159_n164_diversity.csv"), index=False)

    # Paired 2,000-FOV cluster bootstrap CIs (Global & Clean FOV gates)
    rng = np.random.default_rng(164)
    fov_groups = {}
    for d in ("b10", "b01"):
        G = Gs[d]
        fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
        _, inv = np.unique(fk, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        fov_groups[d] = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)

    lbl_raw, lbl_cln = {}, {}
    for d in ("b10", "b01"):
        lr = np.full(len(Gs[d]), -1, dtype=np.int64)
        lc = np.full(len(Gs[d]), -1, dtype=np.int64)
        for i, nm in enumerate(LIN_NAMES):
            lr[gates_global[d][0][nm]] = i
            lc[gates_clean[d][0][nm]] = i
        lbl_raw[d], lbl_cln[d] = lr, lc

    pairs = [
        ("n159_s2_cnxb_ens2", "lin", "n157_lymph_ens2", "lin", "N159 S2 vs N157 S2"),
        ("n160_s2_dz_ens2", "lin", "n144_ens3", "lin", "N160 S2 DZ-Hier vs N144 DZ"),
        ("n161_s2_sbl_ens2", "lin", "n153_s2_sbl_ens2", "lin", "N161 S2 SuperBloom-L vs N153 S2"),
        ("n162_s2_cnxl_ens2", "lin", "n148_cnxl_ens3", "lin", "N162 S2 ConvNeXt-L vs N148 ConvNeXt-L"),
        ("n163_s2_dbl_ens2", "lin", "n151_dbl_ens2", "lin", "N163 S2 DinoBloom-L vs N151 DinoBloom-L"),
        ("n164_s2_cnxb_ens2", "lin", "n159_s2_cnxb_ens2", "lin", "N164 S2 Bayes5c vs N159 S2"),
        ("N159 + SBL2 (50/50)", "lin", "CrossFam-Clean50 [src-reg+lin]", "lin", "N159+SBL2 vs Prior CrossFam-Clean50"),
        ("N159 + N161+N163 (50/50)", "lin", "CrossFam-Clean50 [src-reg+lin]", "lin", "N159+N161+N163 vs Prior CrossFam-Clean50"),
        ("Lymph-4Arch+SBL (159+162+164 + ViTL4)", "lin", "CrossFam-Clean50 [src-reg+lin]", "lin", "Lymph-4Arch+SBL vs Prior CrossFam-Clean50"),
        ("CrossFam-4Arch-Full (Conv+ViT)", "lin", "CrossFam-Clean50 [src-reg+lin]", "lin", "CrossFam-4Arch-Full vs Prior CrossFam-Clean50"),
        ("CrossFam-All6 + Cleanet HLADR", "lin", "E14-wcls0", "reg", "CrossFam-All6+Prior vs E14-wcls0"),
    ]
    boot_rows = []
    n_boot = 2000
    for arm_a, hk_a, arm_b, hk_b, comp_nm in pairs:
        deltas = {k: [] for k in ("min8", "mean8", "CD123", "bal_raw", "bal3_raw", "bal_clean", "bal3_clean", "rec_B_raw", "rec_NK_raw")}
        for _ in range(n_boot):
            pm_a_d, pm_b_d = {m: 0.0 for m in SINGLE8}, {m: 0.0 for m in SINGLE8}
            acc = {k: 0.0 for k in ("bra", "brb", "b3ra", "b3rb", "bca", "bcb", "b3ca", "b3cb", "ba", "bb", "nka", "nkb")}
            for d in ("b10", "b01"):
                grps = fov_groups[d]
                pick = rng.integers(0, len(grps), size=len(grps))
                sub = np.concatenate([grps[i] for i in pick])
                g_sub = Gs[d][sub]
                Pa, Pb = preds_P[d][arm_a][sub], preds_P[d][arm_b][sub]
                for j_loc, mk in enumerate(SINGLE8):
                    j = S8_IDX[j_loc]
                    k = M[g_sub, j] & np.isfinite(Y[g_sub, j])
                    yk = Y[g_sub[k], j]
                    pm_a_d[mk] += 0.5 * float(np.corrcoef(Pa[k, j], yk)[0, 1])
                    pm_b_d[mk] += 0.5 * float(np.corrcoef(Pb[k, j], yk)[0, 1])
                La = preds_L[d][arm_a][sub] if hk_a == "lin" else Pa[:, LIN_COLS]
                Lb = preds_L[d][arm_b][sub] if hk_b == "lin" else Pb[:, LIN_COLS]
                for tag_c, arr_lbl in (("r", lbl_raw[d][sub]), ("c", lbl_cln[d][sub])):
                    ok = arr_lbl >= 0
                    yt, ypa, ypb = arr_lbl[ok], np.argmax(La[ok], 1), np.argmax(Lb[ok], 1)
                    acc[f"b{tag_c}a"] += 0.5 * float(balanced_accuracy_score(yt, ypa))
                    acc[f"b{tag_c}b"] += 0.5 * float(balanced_accuracy_score(yt, ypb))
                    m3 = yt < 3
                    acc[f"b3{tag_c}a"] += 0.5 * float(balanced_accuracy_score(yt[m3], np.argmax(La[ok][m3, :3], 1)))
                    acc[f"b3{tag_c}b"] += 0.5 * float(balanced_accuracy_score(yt[m3], np.argmax(Lb[ok][m3, :3], 1)))
                    if tag_c == "r":
                        mb, mnk = yt == 1, yt == 2
                        acc["ba"] += 0.5 * float((ypa[mb] == 1).mean())
                        acc["bb"] += 0.5 * float((ypb[mb] == 1).mean())
                        acc["nka"] += 0.5 * float((ypa[mnk] == 2).mean())
                        acc["nkb"] += 0.5 * float((ypb[mnk] == 2).mean())
            deltas["min8"].append(min(pm_a_d.values()) - min(pm_b_d.values()))
            deltas["mean8"].append(float(np.mean(list(pm_a_d.values()))) - float(np.mean(list(pm_b_d.values()))))
            deltas["CD123"].append(pm_a_d["CD123"] - pm_b_d["CD123"])
            deltas["bal_raw"].append(acc["bra"] - acc["brb"])
            deltas["bal3_raw"].append(acc["b3ra"] - acc["b3rb"])
            deltas["bal_clean"].append(acc["bca"] - acc["bcb"])
            deltas["bal3_clean"].append(acc["b3ca"] - acc["b3cb"])
            deltas["rec_B_raw"].append(acc["ba"] - acc["bb"])
            deltas["rec_NK_raw"].append(acc["nka"] - acc["nkb"])
        for metric, arr in deltas.items():
            a = np.asarray(arr)
            boot_rows.append(
                dict(
                    comparison=comp_nm, metric=metric,
                    delta_mean=float(a.mean()),
                    ci_lo=float(np.quantile(a, 0.025)),
                    ci_hi=float(np.quantile(a, 0.975)),
                    p_gt_0=float((a > 0).mean()),
                )
            )
    bdf = pd.DataFrame(boot_rows)
    bdf.to_csv(os.path.join(HERE, "BSCCM_n159_n164_bootstrap.csv"), index=False)

    # Write per-item plot.csv files into each item directory (N159..N164)
    item_plot_specs = [
        ("N159-marker-selective-fov-gating-cosine-weigh", "BSCCM_n159_plot.csv", [
            ("n157_lymph", "n157_lymph_s{s}", "lin", 2),
            ("n159_s1_cnxb", "n159_s1_cnxb_s{s}", "lin", 2),
            ("n159_s2_cnxb", "n159_s2_cnxb_s{s}", "lin", 2),
        ]),
        ("N160-dual-zoom-64px-core-context-and-hierarch", "BSCCM_n160_plot.csv", [
            ("n144_dz", "n144_s{s}", "lin", 3),
            ("n160_s1_dz", "n160_s1_dz_s{s}", "lin", 2),
            ("n160_s2_dz", "n160_s2_dz_s{s}", "lin", 2),
        ]),
        ("N161-multi-corpus-lymphocyte-focused-superblo", "BSCCM_n161_plot.csv", [
            ("n153_s2_sbl", "n153_s2_sbl_s{s}", "lin", 2),
            ("n161_s1_sbl", "n161_s1_sbl_s{s}", "lin", 2),
            ("n161_s2_sbl", "n161_s2_sbl_s{s}", "lin", 2),
        ]),
        ("N162-bayes-balanced-5-corpus-lymphocyte-convn", "BSCCM_n162_plot.csv", [
            ("n148_cnxl", "n148_cnxl_s{s}", "lin", 3),
            ("n162_s1_cnxl", "n162_s1_cnxl_s{s}", "lin", 2),
            ("n162_s2_cnxl", "n162_s2_cnxl_s{s}", "lin", 2),
        ]),
        ("N163-bayes-balanced-5-corpus-lymphocyte-dinob", "BSCCM_n163_plot.csv", [
            ("n151_dbl", "n151_dbl_s{s}", "lin", 2),
            ("n163_s1_dbl", "n163_s1_dbl_s{s}", "lin", 2),
            ("n163_s2_dbl", "n163_s2_dbl_s{s}", "lin", 2),
        ]),
        ("N164-bayes-balanced-5-corpus-lymphocyte-convn", "BSCCM_n164_plot.csv", [
            ("n159_s2_cnxb", "n159_s2_cnxb_s{s}", "lin", 2),
            ("n164_s1_cnxb", "n164_s1_cnxb_s{s}", "lin", 2),
            ("n164_s2_cnxb", "n164_s2_cnxb_s{s}", "lin", 2),
        ]),
    ]
    for folder, fname, spec_list in item_plot_specs:
        prows = []
        for grp_lbl, tmpl, hk, n_s in spec_list:
            for s in range(n_s):
                k = f"{tmpl.format(s=s)} [{hk}]"
                prows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[k, "min8"])))
        pd.DataFrame(prows).to_csv(os.path.join(RES, folder, fname), index=False)

    ext_df = score_external_heldout()

    cols_show = [
        "min8", "mean8", "GOAL", "HLADR", "CD123",
        "bal", "macro_prec", "macro_f1", "macro_prauc", "bal3", "rec_T", "rec_B", "rec_NK",
        "clean_bal", "clean_macro_f1", "clean_macro_prauc", "clean_bal3", "clean_rec_T", "clean_rec_B", "clean_rec_NK",
    ]
    print("=== BSCCM N159-N164 SCORES (KEY ROWS) ===")
    key_idx = [i for i in df.index if "_s0" not in i and "_s1 " not in i and not i.endswith("_s1 [lin]") and not i.endswith("_s2 [lin]")]
    print(df.loc[key_idx, cols_show].round(4).to_string())
    print("\n=== PAIRED 2000-FOV BOOTSTRAP DELTAS ===")
    print(bdf.round(4).to_string(index=False))
    print("\n=== EXTERNAL HELD-OUT SUMMARY ===")
    print(ext_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
