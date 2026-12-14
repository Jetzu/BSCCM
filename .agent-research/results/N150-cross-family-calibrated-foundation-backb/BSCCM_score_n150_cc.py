"""Origin: cc (Claude Code, 2026-12-14) - Scorer for N150 Cross-Family Calibrated Foundation Backbones.
Purpose: Evaluate DINOv3-B, DinoBloom-B, and Cytoland (2 seeds x 2 draws) trained with the calibrated
  ResMLPHead(512) + logit-adjusted 6-lineage recipe, quantify cross-family residual error diversity vs
  ConvNeXt backbones, and score cross-family ensembles against N148 / N142-A / E14-wcls0.
Outputs: BSCCM_n150_{scores,confusion,per_lineage,diversity,plot}.csv
"""
from __future__ import annotations

import glob
import itertools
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
SLIDE, FOV = T["slide"], T["fov"]


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def prauc(a, b):
    return float(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def load_run(name):
    p = f"{W}/runs/{name}/eval_preds.npz"
    assert os.path.exists(p), f"missing {p}"
    return np.load(p)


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
        ("n150_dv3", "n150_dv3_s{s}_{d}", 2),
        ("n150_dbl", "n150_dbl_s{s}_{d}", 2),
        ("n150_cyt", "n150_cyt_s{s}_{d}", 2),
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
            preds_P[d][f"{tag}_ens{n_seeds}"] = np.mean(ps, 0)
            if ls:
                preds_L[d][f"{tag}_ens{n_seeds}"] = np.mean(ls, 0)

        cnxb, cnxl, cnxs = "n148_cnxb_ens3", "n148_cnxl_ens3", "n148_cnxs_ens2"
        dv3, dbl, cyt = "n150_dv3_ens2", "n150_dbl_ens2", "n150_cyt_ens2"
        preds_P[d]["N148-ConvNeXt3"] = np.mean([preds_P[d][cnxb], preds_P[d][cnxl], preds_P[d][cnxs]], 0)
        preds_L[d]["N148-ConvNeXt3"] = np.mean([preds_L[d][cnxb], preds_L[d][cnxl], preds_L[d][cnxs]], 0)
        preds_P[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["n144_ens3"], preds_P[d]["N148-ConvNeXt3"]], 0)
        preds_L[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["n144_ens3"], preds_L[d]["N148-ConvNeXt3"]], 0)

        preds_P[d]["N150-Foundation3"] = np.mean([preds_P[d][dv3], preds_P[d][dbl], preds_P[d][cyt]], 0)
        preds_L[d]["N150-Foundation3"] = np.mean([preds_L[d][dv3], preds_L[d][dbl], preds_L[d][cyt]], 0)

        preds_P[d]["CrossFamily-6"] = np.mean([preds_P[d][k] for k in (cnxb, cnxl, cnxs, dv3, dbl, cyt)], 0)
        preds_L[d]["CrossFamily-6"] = np.mean([preds_L[d][k] for k in (cnxb, cnxl, cnxs, dv3, dbl, cyt)], 0)

        preds_P[d]["Super-Calib-6"] = np.mean([preds_P[d]["Calib-All (N142+N144+N148)"], preds_P[d]["N150-Foundation3"], preds_P[d]["n149_s2_cnxb_ens3"]], 0)
        preds_L[d]["Super-Calib-6"] = np.mean([preds_L[d]["Calib-All (N142+N144+N148)"], preds_L[d]["N150-Foundation3"], preds_L[d]["n149_s2_cnxb_ens3"]], 0)

        preds_P[d]["Plain-5 + CrossFamily-6"] = np.mean([preds_P[d]["Plain-5"], preds_P[d]["CrossFamily-6"]], 0)

    def eval_lineage_scores(score6_d):
        cm_norm, ap_d, bal_d, pair_d, sc_d = {}, {}, {}, {}, {}
        for d in ("b10", "b01"):
            S = score6_d[d]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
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
        cm_mean = 0.5 * (cm_norm["b10"] + cm_norm["b01"])
        col_sums = np.maximum(cm_mean.sum(axis=0), 1e-12)
        prec_vec = np.diag(cm_mean) / col_sums
        rec_vec = np.diag(cm_mean)
        f1_vec = 2.0 * prec_vec * rec_vec / np.maximum(prec_vec + rec_vec, 1e-12)
        ap_m = {k: 0.5 * (ap_d["b10"][k] + ap_d["b01"][k]) for k in LIN_NAMES}
        return dict(
            bal_raw=0.5 * (bal_d["b10"] + bal_d["b01"]),
            macro_prec=float(np.mean(prec_vec)),
            macro_f1=float(np.mean(f1_vec)),
            macro_prauc=float(np.mean(list(ap_m.values()))),
            pair_mean=float(np.mean([0.5 * (pair_d["b10"][k] + pair_d["b01"][k]) for k in pair_d["b10"]])),
            slide_ctrl=0.5 * (sc_d["b10"] + sc_d["b01"]),
            **{f"rec_raw_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"prec_raw_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
        ), cm_mean

    rows, cm_rows, lin_rows = [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        rc_e14 = 0.5 * (resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["E14-wcls0"], Gs["b10"]) + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["E14-wcls0"], Gs["b01"]))
        rc_n148 = 0.5 * (resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["N148-ConvNeXt3"], Gs["b10"]) + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["N148-ConvNeXt3"], Gs["b01"]))
        to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        if arm in preds_L["b10"]:
            to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        for hk, sc_d in to_eval:
            lstat, cm_m = eval_lineage_scores(sc_d)
            label = f"{arm} [{hk}]" if hk != "reg" else arm
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(dict(arm=label, base_arm=arm, head=hk, lineage=na, recall=lstat[f"rec_raw_{na}"], precision=lstat[f"prec_raw_{na}"], ap=lstat[f"ap_{na}"]))
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=arm, head=hk, true=na, pred=nb, recall=float(cm_m[i, j])))
            rows.append(dict(
                arm=label, base_arm=arm, head=hk,
                GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                wf_mean8=float(np.mean(list(wfm.values()))),
                resid_E14=rc_e14, resid_N148=rc_n148,
                CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                **lstat,
            ))

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n150_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n150_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n150_per_lineage.csv"), index=False)

    # Diversity matrix across 6 backbone ensembles
    fams = [
        ("n148_cnxb_ens3", "ConvNeXt-B"),
        ("n148_cnxl_ens3", "ConvNeXt-L"),
        ("n148_cnxs_ens2", "ConvNeXt-S"),
        ("n150_dv3_ens2", "DINOv3-B ViT"),
        ("n150_dbl_ens2", "DinoBloom-B ViT"),
        ("n150_cyt_ens2", "Cytoland ConvNeXtV2"),
    ]
    div_rows = []
    for k1, l1 in fams:
        for k2, l2 in fams:
            r = 0.5 * (resid_corr_vs(preds_P["b10"][k1], preds_P["b10"][k2], Gs["b10"]) + resid_corr_vs(preds_P["b01"][k1], preds_P["b01"][k2], Gs["b01"]))
            div_rows.append(dict(fam_a=l1, fam_b=l2, resid_r=r))
    pd.DataFrame(div_rows).to_csv(os.path.join(HERE, "BSCCM_n150_diversity.csv"), index=False)

    plot_rows = []
    for grp_lbl, tmpl, hk, n_s in [
        ("n142a_lin", "n142a_s{s}", "lin", 3),
        ("n148_cnxb_lin", "n148_cnxb_s{s}", "lin", 3),
        ("n150_dv3_lin", "n150_dv3_s{s}", "lin", 2),
        ("n150_dbl_lin", "n150_dbl_s{s}", "lin", 2),
        ("n150_cyt_lin", "n150_cyt_s{s}", "lin", 2),
    ]:
        for s in range(n_s):
            k = f"{tmpl.format(s=s)} [{hk}]"
            plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[k, "min8"])))
    pd.DataFrame(plot_rows).to_csv(os.path.join(HERE, "BSCCM_n150_plot.csv"), index=False)

    show = ["min8", "mean8", "GOAL", "CD19", "HLADR", "CD123", "bal_raw", "macro_prec", "macro_prauc", "resid_N148"]
    print(df[show].round(4).to_string())


if __name__ == "__main__":
    main()
