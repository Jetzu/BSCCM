"""Origin: cc (Claude Code, 2026-12-14) - N152 Review 3 First-Hand Diagnostic Measurements.
Measures:
  1. BSCCM_n152_led_weights.csv: 24-ch LEDGate+patch_embed per-channel gain across N151 ViT-L vs N053 ViT-B/Cytoland.
  2. BSCCM_n152_head_mismatch.csv: Logit scale/mean/std mismatch & reg-vs-lin per-lineage AP across ConvNeXt & ViT-L.
  3. BSCCM_n152_ensemble_sweep.csv: DIAGNOSTIC ONLY sweep of non-equal ConvNeXt/ViT-L weighting and calibrated reg+lin fusion.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score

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


def prauc(a, b):
    return float(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def diag_led_weights():
    runs = [
        "n053_dinov3_b_b10", "n053_dinobloom_b_b10", "n053_cytoland_b10",
        "n150_dv3_s0_b10", "n150_dbl_s0_b10", "n150_cyt_s0_b10",
        "n151_sbl_s0_b10", "n151_sbl_s0_b01", "n151_dbl_s0_b10", "n151_dbl_s0_b01",
        "n151_sbl_mc_s0_b10", "n151_sbl_mc_s0_b01",
    ]
    rows = []
    for rn in runs:
        p = f"{W}/runs/{rn}/result.json"
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        w = np.asarray(j.get("led_weights", []), np.float64)
        ch = j.get("led_channels", [])
        if not len(w):
            continue
        bf_idx = [i for i, c in enumerate(ch) if str(c).startswith("LED")]
        df_idx = [i for i, c in enumerate(ch) if "DF_90" in str(c) or "DF_85" in str(c) or "DF_80" in str(c)]
        ph_idx = [i for i, c in enumerate(ch) if c == "phase"]
        rows.append(dict(
            run=rn,
            w_mean=float(w.mean()),
            w_cv=float(w.std() / max(w.mean(), 1e-9)),
            w_max_min=float(w.max() / max(w.min(), 1e-9)),
            bf_mean=float(w[bf_idx].mean()) if bf_idx else np.nan,
            df_hi_mean=float(w[df_idx].mean()) if df_idx else np.nan,
            phase_w=float(w[ph_idx[0]]) if ph_idx else np.nan,
            top1=f"{ch[int(np.argmax(w))]}:{w.max():.3f}",
            bot1=f"{ch[int(np.argmin(w))]}:{w.min():.3f}",
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "BSCCM_n152_led_weights.csv"), index=False)
    print("=== 1. LED CHANNEL WEIGHT SPECIALIZATION ===")
    print(df.round(3).to_string(index=False))


def diag_heads_and_ensemble():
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
    ]
    P, L, G = {"b10": {}, "b01": {}}, {"b10": {}, "b01": {}}, {}
    gates = {}
    for d in ("b10", "b01"):
        mem, g = e14(d)
        G[d] = g
        pos, neg = {}, {}
        for nm, mk in BS_LIN:
            j = names.index("single:" + mk)
            s = np.where(M[g, j] & np.isfinite(Y[g, j]))[0]
            y = Y[g[s], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos[nm], neg[nm] = s[y > tu], s[y <= tu]
        gates[d] = (pos, neg)
        P[d]["Plain-5"] = np.mean([mem[k] for k in PLAIN5], 0)
        for tag, tmpl, ns_ in specs:
            ps, ls = [], []
            for s in range(ns_):
                z = np.load(f"{W}/runs/{tmpl.format(s=s, d=d)}/eval_preds.npz")
                ps.append(z["P"].astype(np.float64))
                if "L" in z:
                    ls.append(z["L"].astype(np.float64))
            P[d][tag] = np.mean(ps, 0)
            if ls:
                L[d][tag] = np.mean(ls, 0)
        P[d]["N148-ConvNeXt3"] = np.mean([P[d]["n148_cnxb"], P[d]["n148_cnxl"], P[d]["n148_cnxs"]], 0)
        L[d]["N148-ConvNeXt3"] = np.mean([L[d]["n148_cnxb"], L[d]["n148_cnxl"], L[d]["n148_cnxs"]], 0)
        P[d]["N149-S2"] = 0.5 * (P[d]["n149_s2_cnxb"] + P[d]["n149_s2_cnxl"])
        L[d]["N149-S2"] = 0.5 * (L[d]["n149_s2_cnxb"] + L[d]["n149_s2_cnxl"])
        P[d]["Calib-Conv"] = np.mean([P[d]["n142a"], P[d]["n144"], P[d]["N148-ConvNeXt3"], P[d]["N149-S2"]], 0)
        L[d]["Calib-Conv"] = np.mean([L[d]["n142a"], L[d]["n144"], L[d]["N148-ConvNeXt3"], L[d]["N149-S2"]], 0)
        P[d]["ViTL-2"] = 0.5 * (P[d]["n151_sbl"] + P[d]["n151_dbl"])
        L[d]["ViTL-2"] = 0.5 * (L[d]["n151_sbl"] + L[d]["n151_dbl"])

    def eval_all(p_d, l_d=None):
        pms = {m: [] for m in SINGLE8}
        bals, precs, prs = [], [], []
        ap_by = {nm: [] for nm in LIN_NAMES}
        for d in ("b10", "b01"):
            g = G[d]
            for j_loc, mk in enumerate(SINGLE8):
                j = S8_IDX[j_loc]
                k = M[g, j] & np.isfinite(Y[g, j])
                pms[mk].append(float(np.corrcoef(p_d[d][k, j], Y[g[k], j])[0, 1]))
            S = p_d[d][:, LIN_COLS] if l_d is None else l_d[d]
            pos, neg = gates[d]
            y_t = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
            idx = np.concatenate([pos[nm] for nm in LIN_NAMES])
            y_p = np.argmax(S[idx], axis=1)
            bals.append(float(balanced_accuracy_score(y_t, y_p)))
            recs = [float((y_p[y_t == i] == i).mean()) for i in range(6)]
            # per-class precision normalized across classes
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_t, y_p, labels=list(range(6)), normalize="true")
            precs.append(float(np.mean(np.diag(cm) / np.maximum(cm.sum(0), 1e-12))))
            for i, nm in enumerate(LIN_NAMES):
                ap_by[nm].append(prauc(S[pos[nm], i], S[neg[nm], i]))
            prs.append(float(np.mean([ap_by[nm][-1] for nm in LIN_NAMES])))
        pmm = {m: float(np.mean(v)) for m, v in pms.items()}
        g10, g01 = score(p_d["b10"], G["b10"])[0], score(p_d["b01"], G["b01"])[0]
        return dict(
            min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))), GOAL=0.5 * (g10 + g01),
            CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
            bal_raw=float(np.mean(bals)), macro_prec=float(np.mean(precs)), macro_prauc=float(np.mean(prs)),
            ap_B=float(np.mean(ap_by["B"])), ap_Baso=float(np.mean(ap_by["Baso/pDC"])),
        )

    # 2. Head mismatch
    h_rows = []
    for k in ("n142a", "n144", "N148-ConvNeXt3", "N149-S2", "n151_sbl", "n151_dbl", "n151_sbl_mc"):
        pd_k = {d: P[d][k] for d in ("b10", "b01")}
        ld_k = {d: L[d][k] for d in ("b10", "b01")}
        sr = eval_all(pd_k, None)
        sl = eval_all(pd_k, ld_k)
        l_std = float(0.5 * (ld_k["b10"].std() + ld_k["b01"].std()))
        l_min_col_std = float(0.5 * (ld_k["b10"].std(0).min() + ld_k["b01"].std(0).min()))
        l_max_col_std = float(0.5 * (ld_k["b10"].std(0).max() + ld_k["b01"].std(0).max()))
        h_rows.append(dict(
            arm=k, reg_bal=sr["bal_raw"], lin_bal=sl["bal_raw"],
            reg_prauc=sr["macro_prauc"], lin_prauc=sl["macro_prauc"],
            reg_apB=sr["ap_B"], lin_apB=sl["ap_B"],
            reg_apBaso=sr["ap_Baso"], lin_apBaso=sl["ap_Baso"],
            L_std_all=l_std, L_col_std_min=l_min_col_std, L_col_std_max=l_max_col_std,
        ))
    hdf = pd.DataFrame(h_rows)
    hdf.to_csv(os.path.join(HERE, "BSCCM_n152_head_mismatch.csv"), index=False)
    print("\n=== 2. REG vs LIN HEAD MISMATCH ===")
    print(hdf.round(4).to_string(index=False))

    # 3. Diagnostic ensemble weight & calibration sweep
    e_rows = []
    # Normalize each model's L logits per-draw (DIAGNOSTIC: tests if logit-scale mismatch explains averaging loss)
    z_col = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
    z_glob = lambda a: (a - a.mean()) / (a.std() + 1e-9)

    for w_vit in (0.0, 0.15, 0.25, 0.35, 0.50):
        pd_mix = {d: (1.0 - w_vit) * P[d]["N148-ConvNeXt3"] + w_vit * P[d]["n151_sbl"] for d in ("b10", "b01")}
        ld_raw = {d: (1.0 - w_vit) * L[d]["N148-ConvNeXt3"] + w_vit * L[d]["n151_sbl"] for d in ("b10", "b01")}
        ld_zcol = {d: (1.0 - w_vit) * z_col(L[d]["N148-ConvNeXt3"]) + w_vit * z_col(L[d]["n151_sbl"]) for d in ("b10", "b01")}
        ld_reglin = {d: 0.5 * ld_raw[d] + 0.5 * z_col(pd_mix[d][:, LIN_COLS]) for d in ("b10", "b01")}
        for tag, ld_use in [("raw_L", ld_raw), ("zcol_L", ld_zcol), ("fuse_reg_lin", ld_reglin)]:
            st = eval_all(pd_mix, ld_use)
            e_rows.append(dict(base="N148+SBL", w_vit=w_vit, mode=tag, **st))

    # Also test Calib-Conv (N142+N144+N148+N149S2) + ViTL-2 & Plain-5 + Calib-Conv + ViTL-2
    for base_nm, p_c, l_c in [
        ("CalibConv+ViTL2", P, L),
    ]:
        for w_vit in (0.0, 0.20, 0.30, 0.40, 0.50):
            pd_mix = {d: (1.0 - w_vit) * P[d]["Calib-Conv"] + w_vit * P[d]["ViTL-2"] for d in ("b10", "b01")}
            ld_raw = {d: (1.0 - w_vit) * L[d]["Calib-Conv"] + w_vit * L[d]["ViTL-2"] for d in ("b10", "b01")}
            ld_zreg = {d: 0.5 * z_glob(ld_raw[d]) + 0.5 * z_col(pd_mix[d][:, LIN_COLS]) for d in ("b10", "b01")}
            for tag, ld_use in [("raw_L", ld_raw), ("reg_only", None), ("fuse_reg_lin", ld_zreg)]:
                st = eval_all(pd_mix, ld_use)
                e_rows.append(dict(base="CalibConv+ViTL2", w_vit=w_vit, mode=tag, **st))

    # Plain5 + N148 + SBL/ViTL2 regression + best lin
    for w_p5 in (0.35, 0.50):
        for w_vit in (0.20, 0.30):
            w_cn = 1.0 - w_p5 - w_vit
            pd_mix = {d: w_p5 * P[d]["Plain-5"] + w_cn * P[d]["Calib-Conv"] + w_vit * P[d]["ViTL-2"] for d in ("b10", "b01")}
            st_r = eval_all(pd_mix, None)
            ld_f = {d: 0.6 * L[d]["n142a"] + 0.4 * L[d]["N148-ConvNeXt3"] + 0.25 * z_glob(L[d]["ViTL-2"]) + 0.25 * z_col(pd_mix[d][:, LIN_COLS]) for d in ("b10", "b01")}
            st_f = eval_all(pd_mix, ld_f)
            e_rows.append(dict(base=f"P5({w_p5})+Calib({w_cn:.2f})+ViTL({w_vit})", w_vit=w_vit, mode="reg_only", **st_r))
            e_rows.append(dict(base=f"P5({w_p5})+Calib({w_cn:.2f})+ViTL({w_vit})", w_vit=w_vit, mode="fuse_reg_lin", **st_f))

    edf = pd.DataFrame(e_rows)
    edf.to_csv(os.path.join(HERE, "BSCCM_n152_ensemble_sweep.csv"), index=False)
    print("\n=== 3. DIAGNOSTIC ENSEMBLE WEIGHT & FUSION SWEEP (DIAGNOSTIC ONLY) ===")
    print(edf[["base", "w_vit", "mode", "min8", "mean8", "GOAL", "CD19", "HLADR", "bal_raw", "macro_prec", "macro_prauc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    diag_led_weights()
    diag_heads_and_ensemble()
