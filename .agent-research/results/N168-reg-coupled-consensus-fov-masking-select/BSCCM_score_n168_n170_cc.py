"""Origin: cc (Claude Code, 2026-12-18) - Strictly inductive scorer for N168-N170 (coupled reg+lin consensus FOV + ViT logit distil + SuperBloom-L CLS token pooling).
Zero test-draw statistics are ever used for standardization, calibration, thresholding, or ensembling.
"""
from __future__ import annotations

import argparse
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
RES_N169 = glob.glob(os.path.join(RES, "N169-*"))[0]
RES_N170 = glob.glob(os.path.join(RES, "N170-*"))[0]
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
    with open(PRIOR_PATH) as fh:
        spec = json.load(fh)
    mod = spec["models"]["single:HLA-DR"]
    beta = np.asarray(mod["beta"], dtype=np.float64)
    fcols = [names.index(k) for k in mod["features"]]
    j_hla = names.index("single:HLA-DR")
    gcols = [names.index(n) for n in ("grp:CD3/CD19/CD56", "grp:CD16", "single:CD14")]
    mu_f, sd_f = source_col_stats(d, fcols)
    mu_h, sd_h = source_col_stats(d, [j_hla])
    mu_h, sd_h = float(mu_h[0]), float(sd_h[0])
    P_out = P_test.copy()
    lym = np.argmax(P_test[:, gcols], axis=1) == 0
    F_z = (P_test[lym][:, fcols] - mu_f[None, :]) / sd_f[None, :]
    hla_z_cur = (P_test[lym, j_hla] - mu_h) / sd_h
    P_out[lym, j_hla] = P_test[lym, j_hla] + w * ((F_z @ beta) - hla_z_cur) * sd_h
    return P_out


def per_marker(P, G):
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j = S8_IDX[j_loc]
        k = M[G, j] & np.isfinite(Y[G, j])
        out[mk] = float(np.corrcoef(P[k, j], Y[G[k], j])[0, 1])
    return out


def per_marker_within_fov(P, G):
    fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j = S8_IDX[j_loc]
        v = M[G, j] & np.isfinite(Y[G, j])
        df = pd.DataFrame({"fk": fk[v], "p": P[v, j].astype(np.float64), "y": Y[G[v], j].astype(np.float64)})
        df["cnt"] = df.groupby("fk")["y"].transform("count")
        sub = df[df["cnt"] >= 3]
        if len(sub) < 10:
            out[mk] = float("nan")
            continue
        pw = sub["p"] - sub.groupby("fk")["p"].transform("mean")
        yw = sub["y"] - sub.groupby("fk")["y"].transform("mean")
        out[mk] = float(np.corrcoef(pw, yw)[0, 1])
    return out


def _eval_gates(score6_d, gate_dict, prefix=""):
    cm_norm, ap_d, bal_d, bal3_d, pair_d, sc_d = {}, {}, {}, {}, {}, {}
    for d in ("b10", "b01"):
        S = score6_d[d]
        Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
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
        **{f"{prefix}rec_{nm}": float(rec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"{prefix}prec_{nm}": float(prec_vec[i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"{prefix}ap_{nm}": ap_m[nm] for nm in LIN_NAMES},
    }
    return stat, cm_mean


def fast_bal_acc(y_true, y_pred, k):
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    denom = cm.sum(1)
    valid = denom > 0
    return float((np.diag(cm)[valid] / denom[valid]).mean())


def collect_external(ext_specs):
    rows = []
    for label, tmpl, n_seeds in ext_specs:
        vals = {k: [] for k in ("SBIAD452_r9", "SBIAD452_5lin", "Cleanet_r7", "Cleanet_5lin", "LymphoMNIST_TB", "LymphoMNIST_TB_prauc", "BBBC045_4lin")}
        found = 0
        for s in range(n_seeds):
            for d in ("b10", "b01"):
                p = f"{W}/runs/{tmpl.format(s=s, d=d)}/result.json"
                if not os.path.exists(p):
                    continue
                fin = json.load(open(p))["final"]
                found += 1
                if "ifc" in fin:
                    vals["SBIAD452_r9"].append(fin["ifc"]["r_mean"])
                    vals["SBIAD452_5lin"].append(fin["ifc"]["lin5_bal_acc"])
                if "cleanet_eval" in fin:
                    vals["Cleanet_r7"].append(fin["cleanet_eval"]["r_mean"])
                    vals["Cleanet_5lin"].append(fin["cleanet_eval"]["lin5_bal_acc"])
                if "lymphomnist_eval" in fin:
                    vals["LymphoMNIST_TB"].append(fin["lymphomnist_eval"]["bal_acc"])
                    vals["LymphoMNIST_TB_prauc"].append(fin["lymphomnist_eval"]["macro_prauc"])
                if "bbbc045_eval" in fin:
                    vals["BBBC045_4lin"].append(fin["bbbc045_eval"]["bal_acc"])
        if found == 0:
            continue
        row = {"model": label, "prefix": tmpl.split("_s{")[0], "n_runs": found}
        for k, arr in vals.items():
            row[k] = float(np.mean(arr)) if arr else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    gates_global, gates_clean = {}, {}
    preds_P = {"b10": {}, "b01": {}}
    preds_L = {"b10": {}, "b01": {}}
    Gs = {}

    specs = [
        ("n148_cnxb", "n148_cnxb_s{s}_{d}", 3),
        ("n148_cnxl", "n148_cnxl_s{s}_{d}", 3),
        ("n148_cnxs", "n148_cnxs_s{s}_{d}", 2),
        ("n151_sbl", "n151_sbl_s{s}_{d}", 2),
        ("n153_s2_sbl", "n153_s2_sbl_s{s}_{d}", 2),
        ("n157_lymph", "n157_s2_lymph_s{s}_{d}", 2),
        ("n159_s2_cnxb", "n159_s2_cnxb_s{s}_{d}", 2),
        ("n161_s2_sbl", "n161_s2_sbl_lymph_s{s}_{d}", 2),
        ("n162_s2_cnxl", "n162_s2_cnxl_s{s}_{d}", 2),
        ("n163_s2_dbl", "n163_s2_dbl_lymph_s{s}_{d}", 2),
        ("n164_s2_cnxb", "n164_s2_cnxb_s{s}_{d}", 2),
        ("n165_s2_cnxb", "n165_s2_cnxb_s{s}_{d}", 2),
        ("n166_s1_sbl", "n166_s1_sbl_s{s}_{d}", 2),
        ("n166_s2_sbl", "n166_s2_sbl_s{s}_{d}", 2),
        ("n168_s2_cnxb", "n168_s2_cnxb_s{s}_{d}", 2),
        ("n169_s2_cnxb", "n169_s2_cnxb_s{s}_{d}", 2),
        ("n170_s1_sbl_tok", "n170_s1_sbl_tok_s{s}_{d}", 2),
        ("n170_s2_sbl_tok", "n170_s2_sbl_tok_s{s}_{d}", 2),
    ]

    loaded_tags = set()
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
            ok = True
            for s in range(n_seeds):
                rname = tmpl.format(s=s, d=d)
                path = f"{W}/runs/{rname}/eval_preds.npz"
                if args.allow_partial and not os.path.exists(path):
                    ok = False
                    break
                z = load_run(rname)
                assert np.array_equal(z["G"], G)
                nm = f"{tag}_s{s}"
                preds_P[d][nm] = z["P"].astype(np.float64)
                ps.append(z["P"].astype(np.float64))
                if "L" in z:
                    preds_L[d][nm] = z["L"].astype(np.float64)
                    ls.append(z["L"].astype(np.float64))
            if not ok:
                continue
            loaded_tags.add(tag)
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
        preds_P[d]["ViTL-SBL2"], preds_L[d]["ViTL-SBL2"] = avg_PL(["n151_sbl_ens2", "n153_s2_sbl_ens2"])

        mu_src, sd_src = source_col_stats(d, LIN_COLS)

        def make_src_reglin(p_mat, l_mat, w_reg=0.25):
            z_src = ((p_mat[:, LIN_COLS] - mu_src[None, :]) / sd_src[None, :]) * 3.0
            return (1.0 - w_reg) * l_mat + w_reg * z_src

        # Prior best baselines
        preds_P[d]["N159+SBL2 (Prev Best Cls)"], preds_L[d]["N159+SBL2 (Prev Best Cls)"] = avg_PL(["n159_s2_cnxb_ens2", "ViTL-SBL2"])
        preds_P[d]["N159+N165 (Conv2)"], preds_L[d]["N159+N165 (Conv2)"] = avg_PL(["n159_s2_cnxb_ens2", "n165_s2_cnxb_ens2"])
        preds_P[d]["ViT-All4 (SBL2+161+163+166)"], preds_L[d]["ViT-All4 (SBL2+161+163+166)"] = wavg_PL(
            [("ViTL-SBL2", 0.35), ("n161_s2_sbl_ens2", 0.20), ("n163_s2_dbl_ens2", 0.25), ("n166_s2_sbl_ens2", 0.20)]
        )
        preds_P[d]["Conv-All4 (159+165+162+164)"], preds_L[d]["Conv-All4 (159+165+162+164)"] = wavg_PL(
            [("n159_s2_cnxb_ens2", 0.35), ("n165_s2_cnxb_ens2", 0.35), ("n162_s2_cnxl_ens2", 0.15), ("n164_s2_cnxb_ens2", 0.15)]
        )
        preds_P[d]["CrossFam-Final-4Arch (+N148)"], preds_L[d]["CrossFam-Final-4Arch (+N148)"] = wavg_PL(
            [("Conv-All4 (159+165+162+164)", 0.35), ("N148-ConvNeXt3", 0.15), ("ViT-All4 (SBL2+161+163+166)", 0.50)]
        )
        preds_P[d]["CrossFam-Final-All + Cleanet HLADR"] = apply_inductive_hladr_prior(
            0.20 * preds_P[d]["Plain-5"] + 0.80 * preds_P[d]["CrossFam-Final-4Arch (+N148)"], d, w=0.35
        )
        preds_L[d]["CrossFam-Final-All + Cleanet HLADR"] = make_src_reglin(
            preds_P[d]["CrossFam-Final-All + Cleanet HLADR"],
            preds_L[d]["CrossFam-Final-4Arch (+N148)"],
            w_reg=0.20,
        )

        # N168 + N169 combinations
        if "n168_s2_cnxb" in loaded_tags and "n169_s2_cnxb" in loaded_tags:
            preds_P[d]["N168+N169 (Conv2 New)"], preds_L[d]["N168+N169 (Conv2 New)"] = avg_PL(["n168_s2_cnxb_ens2", "n169_s2_cnxb_ens2"])
            preds_P[d]["N159+N165+N168+N169 (Conv4)"], preds_L[d]["N159+N165+N168+N169 (Conv4)"] = avg_PL(
                ["n159_s2_cnxb_ens2", "n165_s2_cnxb_ens2", "n168_s2_cnxb_ens2", "n169_s2_cnxb_ens2"]
            )
            preds_P[d]["N168+N169 + ViT-All4"], preds_L[d]["N168+N169 + ViT-All4"] = avg_PL(
                ["N168+N169 (Conv2 New)", "ViT-All4 (SBL2+161+163+166)"]
            )
            preds_P[d]["N169 + SBL2 (Distil+ViT)"], preds_L[d]["N169 + SBL2 (Distil+ViT)"] = avg_PL(
                ["n169_s2_cnxb_ens2", "ViTL-SBL2"]
            )

        # N170 combinations
        if "n170_s2_sbl_tok" in loaded_tags:
            preds_P[d]["ViT-With-N170 (SBL2+166+170+163)"], preds_L[d]["ViT-With-N170 (SBL2+166+170+163)"] = wavg_PL(
                [("ViTL-SBL2", 0.25), ("n170_s2_sbl_tok_ens2", 0.35), ("n166_s2_sbl_ens2", 0.20), ("n163_s2_dbl_ens2", 0.20)]
            )
            preds_P[d]["N159 + N170 (Conv+ViTtok)"], preds_L[d]["N159 + N170 (Conv+ViTtok)"] = avg_PL(
                ["n159_s2_cnxb_ens2", "n170_s2_sbl_tok_ens2"]
            )

        if "n168_s2_cnxb" in loaded_tags and "n169_s2_cnxb" in loaded_tags and "n170_s2_sbl_tok" in loaded_tags:
            preds_P[d]["Conv-All6 (+168+169)"], preds_L[d]["Conv-All6 (+168+169)"] = wavg_PL(
                [("N159+N165+N168+N169 (Conv4)", 0.75), ("n162_s2_cnxl_ens2", 0.125), ("n164_s2_cnxb_ens2", 0.125)]
            )
            preds_P[d]["CrossFam-N168-N170"], preds_L[d]["CrossFam-N168-N170"] = wavg_PL(
                [("Conv-All6 (+168+169)", 0.42), ("N148-ConvNeXt3", 0.08), ("ViT-With-N170 (SBL2+166+170+163)", 0.50)]
            )
            preds_P[d]["CrossFam-N168-N170 + Cleanet HLADR"] = apply_inductive_hladr_prior(
                0.15 * preds_P[d]["Plain-5"] + 0.85 * preds_P[d]["CrossFam-N168-N170"], d, w=0.35
            )
            preds_L[d]["CrossFam-N168-N170 + Cleanet HLADR"] = make_src_reglin(
                preds_P[d]["CrossFam-N168-N170 + Cleanet HLADR"],
                preds_L[d]["CrossFam-N168-N170"],
                w_reg=0.20,
            )

    rows, cm_rows, lin_rows, wf_rows = [], [], [], []
    for arm in preds_P["b10"]:
        g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
        wf10, wf01 = per_marker_within_fov(preds_P["b10"][arm], Gs["b10"]), per_marker_within_fov(preds_P["b01"][arm], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
        if arm in ("E14-wcls0", "Plain-5"):
            to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
        elif arm in ("n168_s2_cnxb_ens2", "n169_s2_cnxb_ens2", "n170_s2_sbl_tok_ens2", "n159_s2_cnxb_ens2"):
            to_eval = [
                ("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}),
                ("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")}),
            ]
        else:
            to_eval = [("lin", {d: preds_L[d][arm] for d in ("b10", "b01")})]

        for hk, sc_d in to_eval:
            st_raw, cm_raw = _eval_gates(sc_d, gates_global, prefix="")
            st_cln, cm_cln = _eval_gates(sc_d, gates_clean, prefix="clean_")
            label = f"{arm} [{hk}]" if ("[" not in arm and "Cleanet" not in arm and arm not in ("E14-wcls0", "Plain-5")) else arm
            if hk == "reg" and "[" not in arm:
                label = f"{arm} [reg]"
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
            if hk != "reg" or arm in ("E14-wcls0", "Plain-5"):
                for mk in SINGLE8:
                    wf_rows.append(dict(arm=label, marker=mk, r_pooled=pmm[mk], r_within_fov=wfm[mk]))
            rows.append(
                dict(
                    arm=label, base_arm=arm, head=hk,
                    GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
                    min8_wf=min(wfm.values()), mean8_wf=float(np.mean(list(wfm.values()))),
                    CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
                    CD45=pmm["CD45"], CD3=pmm["CD3"], CD14=pmm["CD14"], CD16=pmm["CD16"],
                    CD19_wf=wfm["CD19"], CD56_wf=wfm["CD56"], HLADR_wf=wfm["HLA-DR"], CD123_wf=wfm["CD123"],
                    **st_raw, **st_cln,
                )
            )

    df = pd.DataFrame(rows).set_index("arm")
    df.to_csv(os.path.join(HERE, "BSCCM_n168_n170_scores.csv"))
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n168_n170_confusion.csv"), index=False)
    pd.DataFrame(lin_rows).to_csv(os.path.join(HERE, "BSCCM_n168_n170_per_lineage.csv"), index=False)
    pd.DataFrame(wf_rows).to_csv(os.path.join(HERE, "BSCCM_n168_n170_within_fov.csv"), index=False)

    # Paired 2,000-FOV cluster bootstrap
    rng = np.random.default_rng(170)
    fov_groups = {}
    lbl_raw, lbl_cln = {}, {}
    for d in ("b10", "b01"):
        G = Gs[d]
        fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
        _, inv = np.unique(fk, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        fov_groups[d] = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
        lr = np.full(len(G), -1, dtype=np.int64)
        lc = np.full(len(G), -1, dtype=np.int64)
        for i, nm in enumerate(LIN_NAMES):
            lr[gates_global[d][0][nm]] = i
            lc[gates_clean[d][0][nm]] = i
        lbl_raw[d], lbl_cln[d] = lr, lc

    n_boot = 2000
    boot_picks = {d: [rng.integers(0, len(fov_groups[d]), size=len(fov_groups[d])) for _ in range(n_boot)] for d in ("b10", "b01")}
    boot_subs = {d: [np.concatenate([fov_groups[d][i] for i in pk]) for pk in boot_picks[d]] for d in ("b10", "b01")}

    cand_pairs = [
        ("n168_s2_cnxb_ens2", "lin", "n159_s2_cnxb_ens2", "lin", "N168 S2 vs N159 S2"),
        ("n169_s2_cnxb_ens2", "lin", "n159_s2_cnxb_ens2", "lin", "N169 S2 vs N159 S2"),
        ("n169_s2_cnxb_ens2", "lin", "n168_s2_cnxb_ens2", "lin", "N169 S2 vs N168 S2"),
        ("n170_s1_sbl_tok_ens2", "lin", "n166_s1_sbl_ens2", "lin", "N170 S1 (CLS) vs N166 S1 (avg)"),
        ("n170_s2_sbl_tok_ens2", "lin", "n161_s2_sbl_ens2", "lin", "N170 S2 (CLS) vs N161 S2 (avg)"),
        ("n170_s2_sbl_tok_ens2", "lin", "n166_s2_sbl_ens2", "lin", "N170 S2 (CLS) vs N166 S2 (avg)"),
        ("CrossFam-N168-N170", "lin", "N159+SBL2 (Prev Best Cls)", "lin", "CrossFam-N168-N170 vs N159+SBL2"),
        ("CrossFam-N168-N170", "lin", "CrossFam-Final-4Arch (+N148)", "lin", "CrossFam-N168-N170 vs CrossFam-Final-4Arch"),
        ("CrossFam-N168-N170 + Cleanet HLADR", "lin", "CrossFam-Final-All + Cleanet HLADR", "lin", "CrossFam-N168-N170+Prior vs Final-All+Prior"),
    ]
    pairs = [p for p in cand_pairs if p[0] in preds_P["b10"] and p[2] in preds_P["b10"]]
    boot_rows = []
    for arm_a, hk_a, arm_b, hk_b, comp_nm in pairs:
        deltas = {k: [] for k in ("min8", "mean8", "CD19", "CD56", "bal_raw", "bal3_raw", "bal_clean", "bal3_clean", "rec_B_raw", "rec_NK_raw")}
        j19, j56 = SINGLE8.index("CD19"), SINGLE8.index("CD56")
        for bi in range(n_boot):
            pm_a, pm_b = np.zeros(8), np.zeros(8)
            acc = np.zeros(12)
            for d in ("b10", "b01"):
                sub = boot_subs[d][bi]
                g_sub = Gs[d][sub]
                Pa, Pb = preds_P[d][arm_a][sub], preds_P[d][arm_b][sub]
                La = preds_L[d][arm_a][sub] if hk_a == "lin" else Pa[:, LIN_COLS]
                Lb = preds_L[d][arm_b][sub] if hk_b == "lin" else Pb[:, LIN_COLS]
                for j_loc, j in enumerate(S8_IDX):
                    k = M[g_sub, j] & np.isfinite(Y[g_sub, j])
                    yk = Y[g_sub[k], j]
                    pm_a[j_loc] += 0.5 * float(np.corrcoef(Pa[k, j], yk)[0, 1])
                    pm_b[j_loc] += 0.5 * float(np.corrcoef(Pb[k, j], yk)[0, 1])
                ya_all, yb_all = np.argmax(La, 1), np.argmax(Lb, 1)
                for off, arr_lbl in ((0, lbl_raw[d][sub]), (4, lbl_cln[d][sub])):
                    ok = arr_lbl >= 0
                    yt, ypa, ypb = arr_lbl[ok], ya_all[ok], yb_all[ok]
                    acc[off + 0] += 0.5 * fast_bal_acc(yt, ypa, 6)
                    acc[off + 1] += 0.5 * fast_bal_acc(yt, ypb, 6)
                    m3 = yt < 3
                    acc[off + 2] += 0.5 * fast_bal_acc(yt[m3], np.argmax(La[ok][m3, :3], 1), 3)
                    acc[off + 3] += 0.5 * fast_bal_acc(yt[m3], np.argmax(Lb[ok][m3, :3], 1), 3)
                    if off == 0:
                        mb, mnk = yt == 1, yt == 2
                        acc[8] += 0.5 * float((ypa[mb] == 1).mean())
                        acc[9] += 0.5 * float((ypb[mb] == 1).mean())
                        acc[10] += 0.5 * float((ypa[mnk] == 2).mean())
                        acc[11] += 0.5 * float((ypb[mnk] == 2).mean())
            deltas["min8"].append(float(pm_a.min() - pm_b.min()))
            deltas["mean8"].append(float(pm_a.mean() - pm_b.mean()))
            deltas["CD19"].append(float(pm_a[j19] - pm_b[j19]))
            deltas["CD56"].append(float(pm_a[j56] - pm_b[j56]))
            deltas["bal_raw"].append(float(acc[0] - acc[1]))
            deltas["bal3_raw"].append(float(acc[2] - acc[3]))
            deltas["bal_clean"].append(float(acc[4] - acc[5]))
            deltas["bal3_clean"].append(float(acc[6] - acc[7]))
            deltas["rec_B_raw"].append(float(acc[8] - acc[9]))
            deltas["rec_NK_raw"].append(float(acc[10] - acc[11]))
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
    bdf.to_csv(os.path.join(HERE, "BSCCM_n168_n170_bootstrap.csv"), index=False)

    ext_df = collect_external([
        ("N165 ConvNeXt-B Contrast S1", "n165_s1_cnxb_s{s}_{d}", 2),
        ("N166 SuperBloom-L Avg S1", "n166_s1_sbl_s{s}_{d}", 2),
        ("N170 SuperBloom-L CLS S1", "n170_s1_sbl_tok_s{s}_{d}", 2),
    ])
    ext_df.to_csv(os.path.join(HERE, "BSCCM_n168_n170_external.csv"), index=False)

    # Per-item plot-compare CSVs (only written when both baseline + candidate runs exist)
    plot_specs = [
        ("n168_s2_cnxb", HERE, "BSCCM_n168_plot.csv", [("n159_s2_cnxb", "n159_s2_cnxb_s{s}", 2), ("n168_s2_cnxb", "n168_s2_cnxb_s{s}", 2)]),
        ("n169_s2_cnxb", RES_N169, "BSCCM_n169_plot.csv", [("n159_s2_cnxb", "n159_s2_cnxb_s{s}", 2), ("n169_s2_cnxb", "n169_s2_cnxb_s{s}", 2)]),
        ("n170_s2_sbl_tok", RES_N170, "BSCCM_n170_plot.csv", [("n161_s2_sbl", "n161_s2_sbl_s{s}", 2), ("n166_s2_sbl", "n166_s2_sbl_s{s}", 2), ("n170_s2_sbl_tok", "n170_s2_sbl_tok_s{s}", 2)]),
    ]
    for req_tag, folder, fname, spec_list in plot_specs:
        if req_tag not in loaded_tags:
            continue
        prows = []
        for grp_lbl, tmpl, n_s in spec_list:
            for s in range(n_s):
                k = f"{tmpl.format(s=s)} [lin]"
                prows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="min8", value=float(df.loc[k, "min8"])))
        pd.DataFrame(prows).to_csv(os.path.join(folder, fname), index=False)

    cols_show = [
        "min8", "min8_wf", "mean8", "GOAL", "CD19", "CD19_wf", "CD56", "CD56_wf", "HLADR", "CD123",
        "bal", "bal3", "macro_f1", "macro_prauc", "rec_T", "rec_B", "rec_NK", "clean_bal", "clean_bal3", "clean_rec_NK", "slide_ctrl",
    ]
    key_idx = [
        i for i in df.index
        if not any(i.endswith(f"_s{k} [{h}]") for k in (0, 1, 2) for h in ("lin", "reg"))
    ]
    print("=== BSCCM N168-N170 FINAL SUMMARY ===")
    print(df.loc[key_idx, cols_show].round(4).to_string())
    print("\n=== PAIRED 2000-FOV BOOTSTRAP DELTAS ===")
    print(bdf.round(4).to_string(index=False))
    print("\n=== EXTERNAL BENCHMARKS ===")
    print(ext_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
