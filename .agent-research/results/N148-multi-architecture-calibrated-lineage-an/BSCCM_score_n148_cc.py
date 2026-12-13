"""Origin: cc (Claude Code, 2026-12-13) - Scorer for N148 Multi-Architecture Calibrated Lineage + Full-FOV ResMLP Ensemble.
Purpose: Evaluate all 20 N148 runs across ConvNeXt-B (3s), ConvNeXt-L (3s), ConvNeXt-S (2s), and ResNet-50 (2s),
  their per-architecture ensembles, multi-architecture ensembles (N148-Arch4, N148-ConvNeXt3, N148-Arch4 + N142-A + N144,
  Plain-5 + N148-Arch4), and legacy baselines on alignment (min8, mean8, wf_mean8, GOAL), accuracy (bal_raw, bal_z),
  and precision (macro_prec_raw, macro_prauc, per-lineage precision/recall/F1/AP).
Writes BSCCM_n148_{scores,seeds,confusion,per_lineage,plot}.csv.
"""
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

    arch_specs = [
        ("n148_cnxb", "n148_cnxb_s{s}_{d}", 3),
        ("n148_cnxl", "n148_cnxl_s{s}_{d}", 3),
        ("n148_cnxs", "n148_cnxs_s{s}_{d}", 2),
        ("n148_r50", "n148_r50_s{s}_{d}", 2),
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
        for tag, tmpl, n_seeds in [
            ("n137a", "n137a_reg_s{s}_{d}", 3),
            ("n142a", "n142a_mlabel_s{s}_{d}", 3),
            ("n144", "n144_dz2mlp_s{s}_{d}", 3),
        ] + arch_specs:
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

        preds_P[d]["N148-Arch4"] = np.mean([preds_P[d]["n148_cnxb_ens3"], preds_P[d]["n148_cnxl_ens3"], preds_P[d]["n148_cnxs_ens2"], preds_P[d]["n148_r50_ens2"]], 0)
        preds_L[d]["N148-Arch4"] = np.mean([preds_L[d]["n148_cnxb_ens3"], preds_L[d]["n148_cnxl_ens3"], preds_L[d]["n148_cnxs_ens2"], preds_L[d]["n148_r50_ens2"]], 0)
        preds_P[d]["N148-ConvNeXt3"] = np.mean([preds_P[d]["n148_cnxb_ens3"], preds_P[d]["n148_cnxl_ens3"], preds_P[d]["n148_cnxs_ens2"]], 0)
        preds_L[d]["N148-ConvNeXt3"] = np.mean([preds_L[d]["n148_cnxb_ens3"], preds_L[d]["n148_cnxl_ens3"], preds_L[d]["n148_cnxs_ens2"]], 0)
        preds_P[d]["Plain-5 + N148"] = np.mean([mem[k] for k in PLAIN5] + [preds_P[d]["N148-Arch4"]], 0)
        preds_P[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_P[d]["n142a_ens3"], preds_P[d]["n144_ens3"], preds_P[d]["N148-Arch4"]], 0)
        preds_L[d]["Calib-All (N142+N144+N148)"] = np.mean([preds_L[d]["n142a_ens3"], preds_L[d]["n144_ens3"], preds_L[d]["N148-Arch4"]], 0)

    def eval_lineage_scores(score6_d):
        cm_counts = np.zeros((6, 6), dtype=np.int64)
        cm_norm = {}
        own_d, ap_d, pair_d, bal_raw_d, bal_z_d, sc_d = {}, {}, {}, {}, {}, {}
        for d in ("b10", "b01"):
            S = score6_d[d]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
            pos, neg = gates_unc[d]
            own_d[d] = {nm: auc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
            ap_d[d] = {nm: prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
            pr, scs = {}, []
            for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
                diff = Z[:, i] - Z[:, j]
                val = auc(diff[pos[na]], diff[pos[nb]])
                sc_val = abs(auc(diff[np.r_[pos[na], neg[na]]], diff[np.r_[pos[nb], neg[nb]]]) - 0.5)
                pr[f"{na}_vs_{nb}"] = val
                scs.append(sc_val)
            pair_d[d] = pr
            sc_d[d] = float(np.mean(scs))
            y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
            idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
            y_pred = np.argmax(S[idx_all], axis=1)
            bal_raw_d[d] = float(balanced_accuracy_score(y_true, y_pred))
            bal_z_d[d] = float(balanced_accuracy_score(y_true, np.argmax(Z[idx_all], axis=1)))
            cm_counts += confusion_matrix(y_true, y_pred, labels=list(range(6)))
            cm_norm[d] = confusion_matrix(y_true, y_pred, labels=list(range(6)), normalize="true")

        cm_mean = 0.5 * (cm_norm["b10"] + cm_norm["b01"])
        # Macro precision/recall/F1 on equal-weighted row-normalised proportions OR summed raw counts
        col_sums = np.maximum(cm_mean.sum(axis=0), 1e-12)
        prec_vec = np.diag(cm_mean) / col_sums
        rec_vec = np.diag(cm_mean)
        f1_vec = 2.0 * prec_vec * rec_vec / np.maximum(prec_vec + rec_vec, 1e-12)

        own_m = {k: 0.5 * (own_d["b10"][k] + own_d["b01"][k]) for k in LIN_NAMES}
        ap_m = {k: 0.5 * (ap_d["b10"][k] + ap_d["b01"][k]) for k in LIN_NAMES}
        return dict(
            bal_raw=0.5 * (bal_raw_d["b10"] + bal_raw_d["b01"]),
            bal_z=0.5 * (bal_z_d["b10"] + bal_z_d["b01"]),
            macro_prec=float(np.mean(prec_vec)),
            macro_f1=float(np.mean(f1_vec)),
            macro_prauc=float(np.mean(list(ap_m.values()))),
            own_mean=float(np.mean(list(own_m.values()))),
            pair_mean=float(np.mean([0.5 * (pair_d["b10"][k] + pair_d["b01"][k]) for k in pair_d["b10"]])),
            pair_b01=float(np.mean(list(pair_d["b01"].values()))),
            slide_ctrl=0.5 * (sc_d["b10"] + sc_d["b01"]),
            **{f"rec_raw_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"prec_raw_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"f1_raw_{nm}": float(f1_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
        ), cm_mean

    rows, cm_rows, lin_rows = [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        rc = 0.5 * (
            resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["E14-wcls0"], Gs["b10"])
            + resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["E14-wcls0"], Gs["b01"])
        )
        to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        if arm in preds_L["b10"]:
            to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        for hk, sc_dict in to_eval:
            lstat, cm_m = eval_lineage_scores(sc_dict)
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(dict(
                    arm=f"{arm} [{hk}]" if hk != "reg" else arm,
                    base_arm=arm, head=hk, lineage=na,
                    recall=lstat[f"rec_raw_{na}"], precision=lstat[f"prec_raw_{na}"],
                    f1=lstat[f"f1_raw_{na}"], ap=lstat[f"ap_{na}"],
                ))
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=arm, head=hk, true=na, pred=nb, recall=float(cm_m[i, j])))
            rows.append(dict(
                arm=f"{arm} [{hk}]" if hk != "reg" else arm,
                base_arm=arm, head=hk,
                GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                wf_min8=min(wfm.values()), wf_mean8=float(np.mean(list(wfm.values()))),
                resid_E14=rc,
                CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                **lstat,
            ))

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n148_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n148_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n148_per_lineage.csv"), index=False)

    plot_rows = []
    for grp_lbl, prefix, hk, n_s in [
        ("n137a_reg", "n137a_s", "reg", 3),
        ("n142a_lin", "n142a_s", "lin", 3),
        ("n144_dzmlp_lin", "n144_s", "lin", 3),
        ("n148_cnxb_lin", "n148_cnxb_s", "lin", 3),
        ("n148_cnxl_lin", "n148_cnxl_s", "lin", 3),
    ]:
        for s in range(n_s):
            key = f"{prefix}{s}" if hk == "reg" else f"{prefix}{s} [{hk}]"
            plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[key, "min8"])))
    pd.DataFrame(plot_rows).to_csv(os.path.join(HERE, "BSCCM_n148_plot.csv"), index=False)

    show = ["min8", "mean8", "wf_mean8", "GOAL", "CD19", "HLADR", "CD123", "bal_raw", "macro_prec", "macro_f1", "macro_prauc", "pair_mean", "slide_ctrl"]
    print(df[show].round(4).to_string())


if __name__ == "__main__":
    main()
