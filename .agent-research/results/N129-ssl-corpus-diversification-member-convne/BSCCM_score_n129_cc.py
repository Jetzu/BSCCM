"""Origin: cc (Claude Code, 2026-12-11) - N129 pre-registered scorer.
Purpose: Score N129 multi-corpus SSL encoders (ConvNeXt-B 200ep & ConvNeXt-L 150ep) across b10 & b01
against E14-wcls0, Plain-5, ctrl_b400_3s, and n137a_reg_3s on:
  - Pre-registered residual Pearson r vs E14-wcls0 (<0.85 keep / >=0.88 kill gate).
  - GOAL.md alignment: min8, mean8, wf_min8, wf_mean8, GOAL, all 8 per-marker r.
  - Ensemble complementarity: Plain-5 + N129, E14-wcls0 + N129, Plain-5 + n137a + N129.
  - Uncensored 6-lineage classification (bal_raw, bal_z, macro_prauc, pair_mean, pair_b01, slide_ctrl).
Writes BSCCM_n129_{scores,per_marker,plot}.csv.
"""
import glob, itertools, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from bsccm.lineage import gmm_valley_threshold

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
P85 = glob.glob(RES + "/N085-*/n085_score.py")[0]
src = open(P85).read(); src = src[: src.index("SETS = {")]; ns = {}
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
    m, G = members(d); mem = dict(m)
    for pre in ("n103_cnxb", "n110_cnxl", "n110_cnxb4"):
        a, b = pair(pre, d); mem[pre + "_plain"] = a; mem[pre + "_comp"] = b
    return mem, G


PLAIN5 = ["n048_v9_base", "cnxs_plain", "n103_cnxb_plain", "n110_cnxl_plain", "n110_cnxb4_plain"]
SINGLE8 = ["CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3"]
S8_IDX = [names.index("single:" + m) for m in SINGLE8]
BS_LIN = [("T", "CD3"), ("B", "CD19"), ("NK", "CD56"), ("Mono", "CD14"), ("Neutro", "CD16"), ("Baso/pDC", "CD123")]
LIN_NAMES = [nm for nm, _ in BS_LIN]
LIN_COLS = [names.index("single:" + mk) for _, mk in BS_LIN]
T = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=False)
SLIDE, FOV = T["slide"], T["fov"]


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
    # Pre-registered mean residual correlation over the 11 common GOAL targets (names[:12] excl grp:CD123/HLA-DR/CD14 on b1?)
    # Use all 8 single targets + valid pooled targets cleanly: report both resid11 and resid8.
    rs = []
    for j in S8_IDX:
        k = M[G, j] & np.isfinite(Y[G, j])
        e1 = P[k, j] - Y[G[k], j]
        e2 = Pref[k, j] - Y[G[k], j]
        rs.append(float(np.corrcoef(e1, e2)[0, 1]))
    return float(np.mean(rs))


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def prauc(a, b):
    return float(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


RUNS = [
    ("n137a_s0", "n137a_reg_s0_b10", "n137a_reg_s0_b01"),
    ("n137a_s1", "n137a_reg_s1_b10", "n137a_reg_s1_b01"),
    ("n137a_s2", "n137a_reg_s2_b10", "n137a_reg_s2_b01"),
    ("n129b_plain_s0", "n129_cnxb_mc200_plain_s0_b10", "n129_cnxb_mc200_plain_s0_b01"),
    ("n129b_reg_s0", "n129_cnxb_mc200_reg_s0_b10", "n129_cnxb_mc200_reg_s0_b01"),
    ("n129b_reg_s1", "n129_cnxb_mc200_reg_s1_b10", "n129_cnxb_mc200_reg_s1_b01"),
    ("n129b_reg_s2", "n129_cnxb_mc200_reg_s2_b10", "n129_cnxb_mc200_reg_s2_b01"),
    ("n129l_plain_s0", "n129_cnxl_mc150_plain_s0_b10", "n129_cnxl_mc150_plain_s0_b01"),
    ("n129l_reg_s0", "n129_cnxl_mc150_reg_s0_b10", "n129_cnxl_mc150_reg_s0_b01"),
    ("n129l_reg_s1", "n129_cnxl_mc150_reg_s1_b10", "n129_cnxl_mc150_reg_s1_b01"),
]

preds_P = {"b10": {}, "b01": {}}
Gs, gates_unc = {}, {}
for d in ("b10", "b01"):
    mem, G = e14(d); Gs[d] = G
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
    for arm, r10, r01 in RUNS:
        z = load_run(r10 if d == "b10" else r01); assert np.array_equal(z["G"], G)
        preds_P[d][arm] = z["P"]
    preds_P[d]["n137a_ens3"] = np.mean([preds_P[d][f"n137a_s{s}"] for s in range(3)], 0)
    preds_P[d]["n129b_reg_ens3"] = np.mean([preds_P[d][f"n129b_reg_s{s}"] for s in range(3)], 0)
    preds_P[d]["n129l_reg_ens2"] = np.mean([preds_P[d][f"n129l_reg_s{s}"] for s in range(2)], 0)
    preds_P[d]["n129_ens5_reg"] = np.mean([preds_P[d][f"n129b_reg_s{s}"] for s in range(3)] + [preds_P[d][f"n129l_reg_s{s}"] for s in range(2)], 0)
    preds_P[d]["Plain-5 + n129"] = np.mean([mem[k] for k in PLAIN5] + [preds_P[d]["n129b_reg_ens3"], preds_P[d]["n129l_reg_ens2"]], 0)
    preds_P[d]["E14-wcls0 + n129"] = np.mean(list(mem.values()) + [preds_P[d]["n129b_reg_ens3"], preds_P[d]["n129l_reg_ens2"]], 0)
    preds_P[d]["Plain-5 + n137a + n129"] = np.mean([mem[k] for k in PLAIN5] + [preds_P[d]["n137a_ens3"], preds_P[d]["n129b_reg_ens3"], preds_P[d]["n129l_reg_ens2"]], 0)

rows, pm_rows = [], []
for arm in preds_P["b10"]:
    g10, g01 = score(preds_P["b10"][arm], Gs["b10"])[0], score(preds_P["b01"][arm], Gs["b01"])[0]
    pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
    wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
    pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
    wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
    rc10 = resid_corr_vs(preds_P["b10"][arm], preds_P["b10"]["E14-wcls0"], Gs["b10"])
    rc01 = resid_corr_vs(preds_P["b01"][arm], preds_P["b01"]["E14-wcls0"], Gs["b01"])

    pair_m, bal_z, ap_m, sc_m = [], [], [], []
    for d in ("b10", "b01"):
        S = preds_P[d][arm][:, LIN_COLS]
        Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
        pos, neg = gates_unc[d]
        ap_m.append(float(np.mean([prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)])))
        prs, scs = [], []
        for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
            diff = Z[:, i] - Z[:, j]
            prs.append(auc(diff[pos[na]], diff[pos[nb]]))
            scs.append(abs(auc(diff[np.r_[pos[na], neg[na]]], diff[np.r_[pos[nb], neg[nb]]]) - 0.5))
        pair_m.append(float(np.mean(prs))); sc_m.append(float(np.mean(scs)))
        y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
        idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
        bal_z.append(float(balanced_accuracy_score(y_true, np.argmax(Z[idx_all], axis=1))))

    rows.append(dict(
        arm=arm,
        GOAL=0.5 * (g10 + g01), GOAL_b10=g10, GOAL_b01=g01,
        min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
        wf_min8=min(wfm.values()), wf_mean8=float(np.mean(list(wfm.values()))),
        resid_E14=0.5 * (rc10 + rc01),
        bal_z=float(np.mean(bal_z)), macro_prauc=float(np.mean(ap_m)),
        pair_mean=float(np.mean(pair_m)), slide_ctrl=float(np.mean(sc_m)),
        **pmm,
    ))
    for mk in SINGLE8:
        pm_rows.append(dict(arm=arm, marker=mk, r=pmm[mk], r_b10=pm10[mk], r_b01=pm01[mk], wf_r=wfm[mk]))

df = pd.DataFrame(rows).set_index("arm")
df.to_csv(HERE + "/BSCCM_n129_scores.csv")
pd.DataFrame(pm_rows).to_csv(HERE + "/BSCCM_n129_per_marker.csv", index=False)

plot_rows = []
for grp_lbl, arms_s in [
    ("n137a_reg", ["n137a_s0", "n137a_s1", "n137a_s2"]),
    ("n129b_reg", ["n129b_reg_s0", "n129b_reg_s1", "n129b_reg_s2"]),
    ("n129l_reg", ["n129l_reg_s0", "n129l_reg_s1"]),
]:
    for s_idx, arm in enumerate(arms_s):
        plot_rows.append(dict(arm=grp_lbl, seed=f"s{s_idx}", metric="min8", value=float(df.loc[arm, "min8"])))
pd.DataFrame(plot_rows).to_csv(HERE + "/BSCCM_n129_plot.csv", index=False)

cols_show = ["min8", "mean8", "GOAL", "wf_min8", "wf_mean8", "resid_E14", "bal_z", "pair_mean", "CD19", "HLA-DR", "CD56", "CD123"]
print(df[cols_show].round(4).to_string())
