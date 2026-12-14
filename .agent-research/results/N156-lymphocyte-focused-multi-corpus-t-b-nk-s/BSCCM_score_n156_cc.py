"""Origin: cc (Claude Code, 2026-12-14) - Scorer for N156 Lymphocyte-Focused Multi-Corpus Supervision (LymphoMNIST + S-BIAD452 + Cleanet A8).
Evaluates:
  1. BSCCM inductive cross-draw alignment & 6-lineage classification (+ B/NK recalls & CM) vs N148/N149-S1/N151.
  2. External held-out validation cohorts: S-BIAD452 (sample2 markers + 5-lin B/NK), Cleanet A8 (HD BM 2), LymphoMNIST (test 16k T vs B).
Outputs in .agent-research/results/N156-.../:
  BSCCM_n156_{bsccm_scores,bsccm_confusion,bsccm_per_lineage,ext_summary,ext_markers,ext_confusion,plot}.csv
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


def pearson(p, y):
    p = p.astype(np.float64) - float(np.mean(p))
    y = y.astype(np.float64) - float(np.mean(y))
    return float((p * y).sum() / (np.sqrt((p * p).sum() * (y * y).sum()) + 1e-12))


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


def _cls_stats(logits_sub, y_local, cls_names):
    e = logits_sub - logits_sub.max(1, keepdims=True)
    probs = np.exp(e)
    probs /= probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    k = len(cls_names)
    bal = float(balanced_accuracy_score(y_local, pred))
    cm = confusion_matrix(y_local, pred, labels=list(range(k)), normalize="true")
    col_sums = np.maximum(cm.sum(0), 1e-12)
    prec_bal = float(np.mean(np.diag(cm) / col_sums))
    aps = [float(average_precision_score((y_local == c).astype(int), probs[:, c])) for c in range(k) if (y_local == c).any()]
    rec_raw_precs = [float((y_local[pred == c] == c).mean()) if (pred == c).any() else 0.0 for c in range(k)]
    f1s = [2 * p * r / max(p + r, 1e-12) for p, r in zip(rec_raw_precs, np.diag(cm))]
    out = dict(
        bal_acc=bal,
        macro_prec=float(np.mean(rec_raw_precs)),
        macro_prec_bal=prec_bal,
        macro_f1=float(np.mean(f1s)),
        macro_prauc=float(np.mean(aps)),
    )
    for idx, nm in enumerate(cls_names):
        out[f"rec_{nm}"] = float(cm[idx, idx])
    return out, cm


def score_bsccm():
    gates_unc = {}
    preds_P = {"b10": {}, "b01": {}}
    preds_L = {"b10": {}, "b01": {}}
    Gs = {}

    specs = [
        ("n148_cnxb", "n148_cnxb_s{s}_{d}", 3),
        ("n148_cnxl", "n148_cnxl_s{s}_{d}", 3),
        ("n148_cnxs", "n148_cnxs_s{s}_{d}", 2),
        ("n149_s1_cnxb", "n149_s1_cnxb_s{s}_{d}", 3),
        ("n149_s2_cnxb", "n149_s2_cnxb_s{s}_{d}", 3),
        ("n151_sbl", "n151_sbl_s{s}_{d}", 2),
        ("n156_lymph", "n156_cnxb_lymph_s{s}_{d}", 2),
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

        preds_P[d]["N148-ConvNeXt3"] = np.mean([preds_P[d]["n148_cnxb_ens3"], preds_P[d]["n148_cnxl_ens3"], preds_P[d]["n148_cnxs_ens2"]], 0)
        preds_L[d]["N148-ConvNeXt3"] = np.mean([preds_L[d]["n148_cnxb_ens3"], preds_L[d]["n148_cnxl_ens3"], preds_L[d]["n148_cnxs_ens2"]], 0)
        preds_P[d]["N148 + N156 (50/50)"] = 0.5 * (preds_P[d]["N148-ConvNeXt3"] + preds_P[d]["n156_lymph_ens2"])
        preds_L[d]["N148 + N156 (50/50)"] = 0.5 * (preds_L[d]["N148-ConvNeXt3"] + preds_L[d]["n156_lymph_ens2"])
        preds_P[d]["N148 + SBL + N156"] = np.mean([preds_P[d]["N148-ConvNeXt3"], preds_P[d]["n151_sbl_ens2"], preds_P[d]["n156_lymph_ens2"]], 0)
        preds_L[d]["N148 + SBL + N156"] = np.mean([preds_L[d]["N148-ConvNeXt3"], preds_L[d]["n151_sbl_ens2"], preds_L[d]["n156_lymph_ens2"]], 0)

    def eval_lineage(score6_d):
        cm_norm, ap_d, bal_d, sc_d = {}, {}, {}, {}
        for d in ("b10", "b01"):
            S = score6_d[d]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
            pos, neg = gates_unc[d]
            ap_d[d] = {nm: prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
            scs = []
            for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
                diff = Z[:, i] - Z[:, j]
                scs.append(abs(auc(diff[np.r_[pos[na], neg[na]]], diff[np.r_[pos[nb], neg[nb]]]) - 0.5))
            sc_d[d] = float(np.mean(scs))
            y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
            idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
            y_pred = np.argmax(S[idx_all], axis=1)
            bal_d[d] = float(balanced_accuracy_score(y_true, y_pred))
            cm_norm[d] = confusion_matrix(y_true, y_pred, labels=list(range(6)), normalize="true")
        cm_mean = 0.5 * (cm_norm["b10"] + cm_norm["b01"])
        col_sums = np.maximum(cm_mean.sum(0), 1e-12)
        prec_vec = np.diag(cm_mean) / col_sums
        rec_vec = np.diag(cm_mean)
        f1_vec = 2.0 * prec_vec * rec_vec / np.maximum(prec_vec + rec_vec, 1e-12)
        ap_m = {k: 0.5 * (ap_d["b10"][k] + ap_d["b01"][k]) for k in LIN_NAMES}
        return dict(
            bal_raw=0.5 * (bal_d["b10"] + bal_d["b01"]),
            macro_prec=float(np.mean(prec_vec)),
            macro_f1=float(np.mean(f1_vec)),
            macro_prauc=float(np.mean(list(ap_m.values()))),
            slide_ctrl=0.5 * (sc_d["b10"] + sc_d["b01"]),
            **{f"rec_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
        ), cm_mean

    rows, cm_rows, lin_rows = [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        if arm in preds_L["b10"]:
            to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        for hk, sc_d in to_eval:
            st, cm_m = eval_lineage(sc_d)
            label = f"{arm} [{hk}]" if hk != "reg" else arm
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(dict(arm=label, base_arm=arm, head=hk, lineage=na, recall=st[f"rec_{na}"], ap=st[f"ap_{na}"]))
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=label, head=hk, true=na, pred=nb, recall=float(cm_m[i, j])))
            rows.append(dict(
                arm=label, GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                **st,
            ))

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n156_bsccm_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n156_bsccm_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n156_bsccm_per_lineage.csv"), index=False)

    plot_rows = []
    for grp_lbl, tmpl, hk, n_s in [
        ("n148_cnxb_lin", "n148_cnxb_s{s}", "lin", 3),
        ("n149_s1_cnxb_lin", "n149_s1_cnxb_s{s}", "lin", 3),
        ("n156_lymph_lin", "n156_lymph_s{s}", "lin", 2),
    ]:
        for s in range(n_s):
            plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[f"{tmpl.format(s=s)} [{hk}]", "min8"])))
    pd.DataFrame(plot_rows).to_csv(os.path.join(HERE, "BSCCM_n156_plot.csv"), index=False)
    return df


def score_external():
    n156_all = [f"n156_cnxb_lymph_s{s}_{d}" for s in (0, 1) for d in ("b10", "b01")]
    n156_b10 = [f"n156_cnxb_lymph_s{s}_b10" for s in (0, 1)]
    n156_b01 = [f"n156_cnxb_lymph_s{s}_b01" for s in (0, 1)]
    n149_all = [f"n149_s1_cnxb_s{s}_{d}" for s in (0, 1, 2) for d in ("b10", "b01")] + ["n149_s1_cnxl_s0_b10", "n149_s1_cnxl_s0_b01"]
    sbl_mc_all = [f"n151_sbl_mc_s{s}_{d}" for s in (0, 1) for d in ("b10", "b01")]

    def load_npz_mean(runs_list, fname, key):
        arrs, ref = [], None
        for rn in runs_list:
            p = f"{W}/runs/{rn}/{fname}"
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=False)
            if ref is None:
                ref = {k: z[k] for k in z.files if k != key}
            else:
                assert np.array_equal(z["G"], ref["G"]), f"G mismatch in {rn}/{fname}"
            arrs.append(z[key].astype(np.float64))
        return (np.mean(arrs, 0), ref) if arrs else (None, None)

    models_ext = [
        ("Single-Dataset Baseline", lambda ds: [f"n149_base_{ds}"]),
        ("Unified 5-Dataset ConvNeXt (N149)", lambda _ds: n149_all),
        ("SuperBloom-L Multi-Corpus (N151)", lambda _ds: sbl_mc_all),
        ("Lymph-Focused Multi-Corpus (N156 Draw-1)", lambda _ds: n156_b10),
        ("Lymph-Focused Multi-Corpus (N156 Draw-0)", lambda _ds: n156_b01),
        ("Lymph-Focused Multi-Corpus (N156 All 4)", lambda _ds: n156_all),
    ]

    ext_summary, ext_markers, ext_cms = [], [], []
    for m_lbl, get_runs in models_ext:
        runs_l = get_runs("sbiad452")
        P, ref = load_npz_mean(runs_l, "eval_ifc.npz", "P")
        if P is not None:
            y, m, nms = ref["Y"], ref["M"], [str(x) for x in ref["names"]]
            rs = {nm: pearson(P[m[:, j], j], y[m[:, j], j]) for j, nm in enumerate(nms)}
            for nm, rv in rs.items():
                ext_markers.append(dict(dataset="S-BIAD452", model=m_lbl, marker=nm, r=rv))
            ext_summary.append(dict(
                dataset="S-BIAD452 (markers, sample2)", model=m_lbl, n_eval=len(y),
                primary_metric="r_mean_9", primary_val=float(np.mean(list(rs.values()))),
                CD19_r=rs.get("CD19", np.nan), CD56_r=rs.get("CD56", np.nan), CD3_r=rs.get("CD3", np.nan),
            ))
        L_lin, ref_l = load_npz_mean(runs_l, "eval_ifc_lin.npz", "L_lin")
        if L_lin is not None:
            y_lin = ref_l["Y_lin"]
            val = y_lin >= 0
            c5 = ["T", "B", "NK", "Mono", "Neutro"]
            st, cm = _cls_stats(L_lin[val, :5], y_lin[val], c5)
            ext_summary.append(dict(
                dataset="S-BIAD452 (5-lineage, sample2)", model=m_lbl, n_eval=int(val.sum()),
                primary_metric="bal_acc", primary_val=st["bal_acc"],
                macro_prec=st["macro_prec"], macro_prauc=st["macro_prauc"],
                rec_T=st["rec_T"], rec_B=st["rec_B"], rec_NK=st["rec_NK"],
            ))
            for i, na in enumerate(c5):
                for j, nb in enumerate(c5):
                    ext_cms.append(dict(dataset="S-BIAD452", model=m_lbl, true=na, pred=nb, recall=float(cm[i, j])))

        P_c, ref_c = load_npz_mean(get_runs("cleanet"), "eval_cleanet.npz", "P")
        if P_c is not None:
            y, m, nms = ref_c["Y"], ref_c["M"], [str(x) for x in ref_c["names"]]
            rs = {nm: pearson(P_c[m[:, j], j], y[m[:, j], j]) for j, nm in enumerate(nms)}
            for nm, rv in rs.items():
                ext_markers.append(dict(dataset="Cleanet A8", model=m_lbl, marker=nm, r=rv))
            ext_summary.append(dict(
                dataset="Cleanet A8 (7 markers, HD BM 2)", model=m_lbl, n_eval=len(y),
                primary_metric="r_mean_7", primary_val=float(np.mean(list(rs.values()))),
                CD19_r=rs.get("CD19", np.nan), CD56_r=rs.get("CD56", np.nan), HLADR_r=rs.get("HLA-DR", np.nan),
            ))

        L_lm, ref_lm = load_npz_mean(get_runs("lymphomnist"), "eval_lymphomnist.npz", "L_lin")
        if L_lm is not None:
            yy = ref_lm["Y"]
            st, cm = _cls_stats(L_lm[:, [0, 1]], yy, ["T", "B"])
            ext_summary.append(dict(
                dataset="LymphoMNIST (T vs B, test 16k)", model=m_lbl, n_eval=len(yy),
                primary_metric="bal_acc", primary_val=st["bal_acc"],
                macro_prec=st["macro_prec"], macro_prauc=st["macro_prauc"],
                rec_T=st["rec_T"], rec_B=st["rec_B"],
            ))
            for i, na in enumerate(["T", "B"]):
                for j, nb in enumerate(["T", "B"]):
                    ext_cms.append(dict(dataset="LymphoMNIST", model=m_lbl, true=na, pred=nb, recall=float(cm[i, j])))

    df_s = pd.DataFrame(ext_summary)
    df_s.to_csv(os.path.join(HERE, "BSCCM_n156_ext_summary.csv"), index=False)
    pd.DataFrame(ext_markers).to_csv(os.path.join(HERE, "BSCCM_n156_ext_markers.csv"), index=False)
    pd.DataFrame(ext_cms).to_csv(os.path.join(HERE, "BSCCM_n156_ext_confusion.csv"), index=False)
    return df_s


def main():
    df_b = score_bsccm()
    print("=== BSCCM N156 SCORES ===")
    cols = ["min8", "mean8", "GOAL", "CD19", "HLADR", "CD56", "CD123", "bal_raw", "macro_prec", "macro_prauc", "rec_T", "rec_B", "rec_NK", "rec_Baso/pDC"]
    print(df_b[cols].round(4).to_string())
    df_e = score_external()
    print("\n=== EXTERNAL HELD-OUT VALIDATION (S-BIAD452 + CLEANET A8 + LYMPHOMNIST) ===")
    print(df_e.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
