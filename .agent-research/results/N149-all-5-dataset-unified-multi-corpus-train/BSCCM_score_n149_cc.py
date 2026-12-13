"""Origin: cc (Claude Code, 2026-12-13) - Scorer for N149 All-5-Dataset Unified Multi-Corpus Suite.
Purpose:
  1. Score BSCCM cross-draw alignment, accuracy, precision/PR-AUC, and 6x6 confusion matrices for Stage 1
     (Unified All-5-Dataset Generalist) and Stage 2 (Target-Adapted BSCCM Fine-Tune) vs N142-A / N148 / E14-wcls0.
  2. Score ALL 4 external held-out validation sets (`S-BIAD452 sample2`, `Cleanet HD BM 2`, `BBBC045 CRF130+CRF132`,
     `Guck split==1`), comparing Single-Dataset ConvNeXt-B Baselines vs Stage-1 Unified Multi-Corpus models.
Outputs in results dir:
  BSCCM_n149_bsccm_{scores,confusion,per_lineage}.csv
  BSCCM_n149_ext_{summary,markers,confusion}.csv
  BSCCM_n149_plot.csv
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
ALL6_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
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


def load_run_if_exists(name):
    p = f"{W}/runs/{name}/eval_preds.npz"
    return np.load(p) if os.path.exists(p) else None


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


def score_bsccm():
    gates_unc = {}
    preds_P = {"b10": {}, "b01": {}}
    preds_L = {"b10": {}, "b01": {}}
    Gs = {}

    specs = [
        ("n142a", "n142a_mlabel_s{s}_{d}", 3),
        ("n148_cnxb", "n148_cnxb_s{s}_{d}", 3),
        ("n148_cnxl", "n148_cnxl_s{s}_{d}", 3),
        ("n148_cnxs", "n148_cnxs_s{s}_{d}", 2),
        ("n149_s1_cnxb", "n149_s1_cnxb_s{s}_{d}", 3),
        ("n149_s1_cnxl", "n149_s1_cnxl_s{s}_{d}", 1),
        ("n149_s2_cnxb", "n149_s2_cnxb_s{s}_{d}", 3),
        ("n149_s2_cnxl", "n149_s2_cnxl_s{s}_{d}", 1),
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
                z = load_run_if_exists(tmpl.format(s=s, d=d))
                if z is None:
                    continue
                assert np.array_equal(z["G"], G)
                nm = f"{tag}_s{s}"
                preds_P[d][nm] = z["P"].astype(np.float64)
                ps.append(z["P"].astype(np.float64))
                if "L" in z:
                    preds_L[d][nm] = z["L"].astype(np.float64)
                    ls.append(z["L"].astype(np.float64))
            if ps:
                preds_P[d][f"{tag}_ens{len(ps)}"] = np.mean(ps, 0)
            if ls:
                preds_L[d][f"{tag}_ens{len(ls)}"] = np.mean(ls, 0)

        if all(k in preds_P[d] for k in ("n148_cnxb_ens3", "n148_cnxl_ens3", "n148_cnxs_ens2")):
            preds_P[d]["N148-ConvNeXt3"] = np.mean([preds_P[d]["n148_cnxb_ens3"], preds_P[d]["n148_cnxl_ens3"], preds_P[d]["n148_cnxs_ens2"]], 0)
            preds_L[d]["N148-ConvNeXt3"] = np.mean([preds_L[d]["n148_cnxb_ens3"], preds_L[d]["n148_cnxl_ens3"], preds_L[d]["n148_cnxs_ens2"]], 0)

        for st in ("s1", "s2"):
            kb, kl = f"n149_{st}_cnxb_ens3", f"n149_{st}_cnxl_ens1"
            if kb in preds_P[d] and kl in preds_P[d]:
                preds_P[d][f"N149-{st.upper()}-Blend"] = 0.5 * (preds_P[d][kb] + preds_P[d][kl])
                preds_L[d][f"N149-{st.upper()}-Blend"] = 0.5 * (preds_L[d][kb] + preds_L[d][kl])

        if "N149-S2-Blend" in preds_P[d] and "N148-ConvNeXt3" in preds_P[d]:
            preds_P[d]["N149-S2 + N148"] = 0.5 * (preds_P[d]["N149-S2-Blend"] + preds_P[d]["N148-ConvNeXt3"])
            preds_L[d]["N149-S2 + N148"] = 0.5 * (preds_L[d]["N149-S2-Blend"] + preds_L[d]["N148-ConvNeXt3"])

    def eval_lin(score6_d):
        cm_norm, ap_d, bal_d, pair_d = {}, {}, {}, {}
        for d in ("b10", "b01"):
            S = score6_d[d]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
            pos, neg = gates_unc[d]
            ap_d[d] = {nm: prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
            pr = {}
            for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
                pr[f"{na}_vs_{nb}"] = auc((Z[:, i] - Z[:, j])[pos[na]], (Z[:, i] - Z[:, j])[pos[nb]])
            pair_d[d] = pr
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
            **{f"rec_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"prec_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
            **{f"ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
        ), cm_mean

    rows, cm_rows, lin_rows = [], [], []
    common_arms = [a for a in preds_P["b10"] if a in preds_P["b01"]]
    for arm in common_arms:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        if arm in preds_L["b10"] and arm in preds_L["b01"]:
            to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        for hk, sc_d in to_eval:
            lstat, cm_m = eval_lin(sc_d)
            label = f"{arm} [{hk}]" if hk != "reg" else arm
            for i, na in enumerate(LIN_NAMES):
                lin_rows.append(dict(arm=label, base_arm=arm, head=hk, lineage=na, recall=lstat[f"rec_{na}"], precision=lstat[f"prec_{na}"], ap=lstat[f"ap_{na}"]))
                for j, nb in enumerate(LIN_NAMES):
                    cm_rows.append(dict(arm=label, true=na, pred=nb, recall=float(cm_m[i, j])))
            rows.append(dict(
                arm=label, base_arm=arm, head=hk,
                GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                wf_mean8=float(np.mean(list(wfm.values()))),
                CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                **lstat,
            ))
    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n149_bsccm_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n149_bsccm_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n149_bsccm_per_lineage.csv"), index=False)

    plot_rows = []
    for grp_lbl, tmpl, hk, n_s in [
        ("n142a_lin", "n142a_s{s}", "lin", 3),
        ("n148_cnxb_lin", "n148_cnxb_s{s}", "lin", 3),
        ("n149_s1_cnxb_lin", "n149_s1_cnxb_s{s}", "lin", 3),
        ("n149_s2_cnxb_lin", "n149_s2_cnxb_s{s}", "lin", 3),
    ]:
        for s in range(n_s):
            k = f"{tmpl.format(s=s)} [{hk}]"
            if k in df.index:
                plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[k, "min8"])))
    pd.DataFrame(plot_rows).to_csv(os.path.join(HERE, "BSCCM_n149_plot.csv"), index=False)
    return df


def _cls_stats(logits_sub, y_local, cls_names):
    e = logits_sub - logits_sub.max(1, keepdims=True)
    probs = np.exp(e)
    probs /= probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    k = len(cls_names)
    bal = float(balanced_accuracy_score(y_local, pred))
    cm = confusion_matrix(y_local, pred, labels=list(range(k)), normalize="true")
    col_sums = np.maximum(cm.sum(0), 1e-12)
    prec_norm = float(np.mean(np.diag(cm) / col_sums))
    aps = [float(average_precision_score((y_local == c).astype(int), probs[:, c])) for c in range(k) if (y_local == c).any()]
    rec_raw_precs = [float((y_local[pred == c] == c).mean()) if (pred == c).any() else 0.0 for c in range(k)]
    f1s = [2 * p * r / max(p + r, 1e-12) for p, r in zip(rec_raw_precs, np.diag(cm))]
    return dict(
        bal_acc=bal,
        macro_prec=float(np.mean(rec_raw_precs)),
        macro_prec_bal=prec_norm,
        macro_f1=float(np.mean(f1s)),
        macro_prauc=float(np.mean(aps)),
    ), cm


def score_external():
    s1_b10 = [f"n149_s1_cnxb_s{s}_b10" for s in (0, 1, 2)] + ["n149_s1_cnxl_s0_b10"]
    s1_b01 = [f"n149_s1_cnxb_s{s}_b01" for s in (0, 1, 2)] + ["n149_s1_cnxl_s0_b01"]
    s1_cnxb = [f"n149_s1_cnxb_s{s}_{d}" for s in (0, 1, 2) for d in ("b10", "b01")]
    s1_all = s1_b10 + s1_b01

    ext_summary, ext_markers, ext_cms = [], [], []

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
        ("Unified 5-Dataset (ConvNeXt-B)", lambda _ds: s1_cnxb),
        ("Unified 5-Dataset (Draw-1 BSCCM arm)", lambda _ds: s1_b10),
        ("Unified 5-Dataset (Draw-0 BSCCM arm)", lambda _ds: s1_b01),
        ("Unified 5-Dataset (All 8 Ens.)", lambda _ds: s1_all),
    ]

    # 1. S-BIAD452 markers + 5-lineage
    for m_lbl, get_runs in models_ext:
        runs_l = get_runs("sbiad452")
        P, ref = load_npz_mean(runs_l, "eval_ifc.npz", "P")
        if P is not None:
            y, m, nms = ref["Y"], ref["M"], [str(x) for x in ref["names"]]
            rs = {}
            for j, nm in enumerate(nms):
                v = m[:, j]
                rs[nm] = pearson(P[v, j], y[v, j])
                ext_markers.append(dict(dataset="S-BIAD452", model=m_lbl, marker=nm, r=rs[nm], n=int(v.sum())))
            overlap5 = ["CD14", "CD19", "CD3", "CD45", "CD56"]
            ext_summary.append(dict(
                dataset="S-BIAD452 (markers, sample2)", model=m_lbl, n_eval=len(y),
                primary_metric="r_mean_9", primary_val=float(np.mean(list(rs.values()))),
                secondary_metric="r_overlap_5", secondary_val=float(np.mean([rs[k] for k in overlap5])),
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
                secondary_metric="macro_prauc", secondary_val=st["macro_prauc"],
                macro_prec=st["macro_prec"], macro_f1=st["macro_f1"],
            ))
            for i, na in enumerate(c5):
                for j, nb in enumerate(c5):
                    ext_cms.append(dict(dataset="S-BIAD452", model=m_lbl, true=na, pred=nb, recall=float(cm[i, j])))

    # 2. Cleanet 7 markers (HD BM 2)
    for m_lbl, get_runs in models_ext:
        runs_l = get_runs("cleanet")
        P, ref = load_npz_mean(runs_l, "eval_cleanet.npz", "P")
        if P is not None:
            y, m, nms = ref["Y"], ref["M"], [str(x) for x in ref["names"]]
            rs = {}
            for j, nm in enumerate(nms):
                v = m[:, j]
                rs[nm] = pearson(P[v, j], y[v, j])
                ext_markers.append(dict(dataset="Cleanet A8", model=m_lbl, marker=nm, r=rs[nm], n=int(v.sum())))
            ext_summary.append(dict(
                dataset="Cleanet A8 (7 markers, HD BM 2)", model=m_lbl, n_eval=len(y),
                primary_metric="r_mean_7", primary_val=float(np.mean(list(rs.values()))),
                secondary_metric="CD19_r", secondary_val=rs.get("CD19", np.nan),
            ))

    # 3. BBBC045 (CRF130+CRF132, 4 lineages) & Guck (split==1, 6 lineages)
    for ds_key, ds_lbl in [("bbbc045", "BBBC045 (4-lineage, 2 donors)"), ("guck", "Guck RT-DC (6-lineage, split 1)")]:
        for m_lbl, get_runs in models_ext:
            runs_l = get_runs(ds_key)
            L_lin, ref = load_npz_mean(runs_l, f"eval_{ds_key}.npz", "L_lin")
            if L_lin is not None:
                yy = ref["Y"]
                acols = [int(c) for c in ref["active_cols"]]
                cls_names = [ALL6_NAMES[c] for c in acols]
                lut = {c: i for i, c in enumerate(acols)}
                y_loc = np.array([lut[int(c)] for c in yy], dtype=np.int64)
                st, cm = _cls_stats(L_lin[:, acols], y_loc, cls_names)
                ext_summary.append(dict(
                    dataset=ds_lbl, model=m_lbl, n_eval=len(yy),
                    primary_metric="bal_acc", primary_val=st["bal_acc"],
                    secondary_metric="macro_prauc", secondary_val=st["macro_prauc"],
                    macro_prec=st["macro_prec"], macro_f1=st["macro_f1"],
                ))
                for i, na in enumerate(cls_names):
                    for j, nb in enumerate(cls_names):
                        ext_cms.append(dict(dataset=ds_key, model=m_lbl, true=na, pred=nb, recall=float(cm[i, j])))

    df_s = pd.DataFrame(ext_summary)
    df_s.to_csv(os.path.join(HERE, "BSCCM_n149_ext_summary.csv"), index=False)
    pd.DataFrame(ext_markers).to_csv(os.path.join(HERE, "BSCCM_n149_ext_markers.csv"), index=False)
    pd.DataFrame(ext_cms).to_csv(os.path.join(HERE, "BSCCM_n149_ext_confusion.csv"), index=False)
    return df_s


def main():
    df_b = score_bsccm()
    print("=== BSCCM HELD-OUT VALIDATION ===")
    cols = ["min8", "mean8", "wf_mean8", "GOAL", "CD19", "HLADR", "CD123", "bal_raw", "macro_prec", "macro_f1", "macro_prauc", "pair_mean"]
    print(df_b[[c for c in cols if c in df_b.columns]].round(4).to_string())
    df_e = score_external()
    if len(df_e):
        print("\n=== EXTERNAL HELD-OUT VALIDATION SUITE ===")
        print(df_e.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
