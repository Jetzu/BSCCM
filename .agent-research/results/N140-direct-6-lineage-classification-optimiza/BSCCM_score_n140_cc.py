"""Origin: cc (Claude Code, 2026-12-11) - N140 pre-registered 3-seed lineage classification & alignment scorer.
Purpose: Score N140 Arm A (BSCCM-only masked focal + within-slide AUROC) and Arm B (+ S-BIAD452 246k
5-lineage joint CE) across 3 seeds against n137a_reg_3s, ctrl_b400_3s, Plain-5, and E14-wcls0 on:
  - 6-lineage classification (N097 protocol: bal_acc6, per-lineage recall T/B/NK/Mono/Neutro/Baso,
    own-slide mean/min AUROC, 15-pair mean/min AUROC, T vs B, slide-control leakage), evaluated BOTH
    from continuous reg head `z(P)` AND from dedicated lineage head `z(L)`!
  - Continuous marker correlation (GOAL.md min8, mean8, wf_mean8, legacy GOAL, per-marker r).
Writes BSCCM_n140_scores.csv, BSCCM_n140_confusion.csv, BSCCM_n140_pairs.csv, BSCCM_n140_seeds.csv, BSCCM_n140_plot.csv.
"""
import glob, itertools, os, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.mixture import GaussianMixture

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


def valley(y):
    g = GaussianMixture(2, random_state=0).fit(y[:, None])
    lo, hi = np.sort(g.means_.ravel())
    xs = np.linspace(lo, hi, 400)
    return float(xs[np.argmin(g.score_samples(xs[:, None]))])


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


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


CTRL_SEEDS = [
    ("n110_cnxb4_plain_s0_b10", "n130_n110_cnxb4_plain_s0_wcls0_b01"),
    ("n110_cnxb4_plain_s1_b10", "n130_n110_cnxb4_plain_s1_wcls0_b01"),
    ("n134_ctrl_b400_s2_b10",   "n134_ctrl_b400_s2_b01"),
]
N137A_SEEDS = [(f"n137a_reg_s{s}_b10", f"n137a_reg_s{s}_b01") for s in range(3)]
N140A_SEEDS = [(f"n140a_lin_s{s}_b10", f"n140a_lin_s{s}_b01") for s in range(3)]
N140B_SEEDS = [(f"n140b_lin_ext_s{s}_b10", f"n140b_lin_ext_s{s}_b01") for s in range(3)]

gates = {}
preds_P = {"b10": {}, "b01": {}}
preds_L = {"b10": {}, "b01": {}}
Gs = {}

for d in ("b10", "b01"):
    mem, G = e14(d); Gs[d] = G
    pos, neg = {}, {}
    for nm, mk in BS_LIN:
        j = names.index("single:" + mk)
        s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
        y = Y[G[s], j]; t = valley(y)
        if mk not in ("CD16", "CD45"):
            med = np.median(y); t = max(t, med + 3.0 * 1.4826 * np.median(np.abs(y - med)))
        pos[nm], neg[nm] = s[y > t], s[y <= t]
    gates[d] = (pos, neg)

    preds_P[d]["E14-wcls0"] = np.mean(list(mem.values()), 0)
    preds_P[d]["Plain-5"] = np.mean([mem[k] for k in PLAIN5], 0)
    for tag, slist in [("ctrl", CTRL_SEEDS), ("n137a", N137A_SEEDS), ("n140a", N140A_SEEDS), ("n140b", N140B_SEEDS)]:
        ps, ls = [], []
        for s, (r10, r01) in enumerate(slist):
            z = load_run(r10 if d == "b10" else r01); assert np.array_equal(z["G"], G)
            preds_P[d][f"{tag}_s{s}"] = z["P"]; ps.append(z["P"])
            if "L" in z:
                preds_L[d][f"{tag}_s{s}"] = z["L"]; ls.append(z["L"])
        preds_P[d][f"{tag}_ens3"] = np.mean(ps, 0)
        if ls:
            preds_L[d][f"{tag}_ens3"] = np.mean(ls, 0)

    preds_P[d]["n140a+b_ens6"] = 0.5 * (preds_P[d]["n140a_ens3"] + preds_P[d]["n140b_ens3"])
    preds_L[d]["n140a+b_ens6"] = 0.5 * (preds_L[d]["n140a_ens3"] + preds_L[d]["n140b_ens3"])
    preds_P[d]["Plain-5 + n140a"] = np.mean([mem[k] for k in PLAIN5] + [preds_P[d]["n140a_ens3"]], 0)
    preds_P[d]["Plain-5 + n140b"] = np.mean([mem[k] for k in PLAIN5] + [preds_P[d]["n140b_ens3"]], 0)
    preds_P[d]["E14-wcls0 + n140a"] = np.mean(list(mem.values()) + [preds_P[d]["n140a_ens3"]], 0)
    preds_P[d]["E14-wcls0 + n140b"] = np.mean(list(mem.values()) + [preds_P[d]["n140b_ens3"]], 0)


def eval_lineage_scores(score6_d, arm_label, head_kind):
    cm_list = {}
    own_d, pair_d, bal6_d, sc_d = {}, {}, {}, {}
    pair_rows_loc = []
    for d in ("b10", "b01"):
        S = score6_d[d]
        Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
        pos, neg = gates[d]
        own_d[d] = {nm: auc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)}
        pr, scs = {}, []
        for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2):
            diff = Z[:, i] - Z[:, j]
            val = auc(diff[pos[na]], diff[pos[nb]])
            sc_val = abs(auc(diff[np.r_[pos[na], neg[na]]], diff[np.r_[pos[nb], neg[nb]]]) - 0.5)
            pr[f"{na}_vs_{nb}"] = val
            scs.append(sc_val)
            pair_rows_loc.append(dict(arm=arm_label, head=head_kind, direction=d, A=na, B=nb, auroc=val, slide_ctrl=sc_val))
        pair_d[d] = pr; sc_d[d] = float(np.mean(scs))
        y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
        idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
        y_pred = np.argmax(Z[idx_all], axis=1)
        bal6_d[d] = float(balanced_accuracy_score(y_true, y_pred))
        cm_list[d] = confusion_matrix(y_true, y_pred, normalize="true")
    own_m = {k: 0.5 * (own_d["b10"][k] + own_d["b01"][k]) for k in LIN_NAMES}
    pair_m = {k: 0.5 * (pair_d["b10"][k] + pair_d["b01"][k]) for k in pair_d["b10"]}
    cm_mean = 0.5 * (cm_list["b10"] + cm_list["b01"])
    return dict(
        own_mean=float(np.mean(list(own_m.values()))),
        own_min=float(min(own_m.values())),
        pair_mean=float(np.mean(list(pair_m.values()))),
        pair_min=float(min(pair_m.values())),
        bal_acc6=0.5 * (bal6_d["b10"] + bal6_d["b01"]),
        bal6_b10=bal6_d["b10"],
        bal6_b01=bal6_d["b01"],
        T_vs_B=pair_m["T_vs_B"],
        T_vs_NK=pair_m["T_vs_NK"],
        B_vs_Neutro=pair_m["B_vs_Neutro"],
        Neutro_vs_Baso=pair_m["Neutro_vs_Baso/pDC"],
        slide_ctrl=0.5 * (sc_d["b10"] + sc_d["b01"]),
        **{f"rec_{nm}": float(cm_mean[i, i]) for i, nm in enumerate(LIN_NAMES)},
        **{f"own_{nm}": own_m[nm] for nm in LIN_NAMES},
    ), cm_mean, pair_rows_loc


rows, cm_rows, pair_rows = [], [], []
for arm in preds_P["b10"]:
    g10 = score(preds_P["b10"][arm], Gs["b10"])[0]
    g01 = score(preds_P["b01"][arm], Gs["b01"])[0]
    pm10, pm01 = per_marker(preds_P["b10"][arm], Gs["b10"]), per_marker(preds_P["b01"][arm], Gs["b01"])
    wf10, wf01 = within_fov_r(preds_P["b10"][arm], Gs["b10"]), within_fov_r(preds_P["b01"][arm], Gs["b01"])
    pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
    wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
    # Evaluate both reg-based 6-lineage scores and (if present) dedicated lin-head 6-lineage scores
    to_eval = [("reg", {d: preds_P[d][arm][:, LIN_COLS] for d in ("b10", "b01")})]
    if arm in preds_L["b10"]:
        to_eval.append(("lin", {d: preds_L[d][arm] for d in ("b10", "b01")}))
        # Also evaluate 50/50 z-blend of reg + lin!
        blend_d = {}
        for d in ("b10", "b01"):
            rp = preds_P[d][arm][:, LIN_COLS]
            lp = preds_L[d][arm]
            zr = (rp - rp.mean(0)) / (rp.std(0) + 1e-9)
            zl = (lp - lp.mean(0)) / (lp.std(0) + 1e-9)
            blend_d[d] = 0.5 * (zr + zl)
        to_eval.append(("reg+lin", blend_d))

    for hk, sc_dict in to_eval:
        lstat, cm_m, prows = eval_lineage_scores(sc_dict, arm, hk)
        pair_rows.extend(prows)
        for i, na in enumerate(LIN_NAMES):
            for j, nb in enumerate(LIN_NAMES):
                cm_rows.append(dict(arm=arm, head=hk, true=na, pred=nb, recall=float(cm_m[i, j])))
        rows.append(dict(
            arm=f"{arm} [{hk}]" if hk != "reg" else arm,
            base_arm=arm, head=hk,
            GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), mean8=float(np.mean(list(pmm.values()))),
            wf_min8=min(wfm.values()), wf_mean8=float(np.mean(list(wfm.values()))),
            CD19=pmm["CD19"], HLADR=pmm["HLA-DR"], CD56=pmm["CD56"], CD123=pmm["CD123"],
            **lstat,
        ))

df = pd.DataFrame(rows).set_index("arm")
df.to_csv(HERE + "/BSCCM_n140_scores.csv")
pd.DataFrame(cm_rows).to_csv(HERE + "/BSCCM_n140_confusion.csv", index=False)
pd.DataFrame(pair_rows).to_csv(HERE + "/BSCCM_n140_pairs.csv", index=False)

# 3-seed mean +- SD table
seed_stats = []
for grp, prefix, hk in [
    ("ctrl_b400_3s [reg]", "ctrl_s", "reg"),
    ("n137a_reg_3s [reg]", "n137a_s", "reg"),
    ("n140a_lin_3s [reg]", "n140a_s", "reg"),
    ("n140a_lin_3s [lin]", "n140a_s", "lin"),
    ("n140b_ext_3s [reg]", "n140b_s", "reg"),
    ("n140b_ext_3s [lin]", "n140b_s", "lin"),
]:
    names_s = [f"{prefix}{s}" if hk == "reg" else f"{prefix}{s} [{hk}]" for s in range(3)]
    sub = df.loc[names_s]
    rec = {"group": grp}
    for col in ("bal_acc6", "pair_mean", "pair_min", "own_mean", "own_min", "T_vs_B", "slide_ctrl", "GOAL", "min8", "mean8", "wf_mean8", "rec_B", "rec_Baso/pDC", "rec_NK", "rec_T"):
        rec[col + "_mean"] = float(sub[col].mean())
        rec[col + "_sd"] = float(sub[col].std(ddof=1))
    seed_stats.append(rec)
sdf = pd.DataFrame(seed_stats).set_index("group")
sdf.to_csv(HERE + "/BSCCM_n140_seeds.csv")

# Plot CSV for work-log plot-compare (using per-seed bal_acc6 for <= 6 non-baseline arms + 1 baseline)
plot_rows = []
for grp_lbl, prefix, hk in [
    ("n137a_reg", "n137a_s", "reg"),
    ("ctrl_b400", "ctrl_s", "reg"),
    ("n140a_reg_head", "n140a_s", "reg"),
    ("n140a_lin_head", "n140a_s", "lin"),
    ("n140b_reg_head", "n140b_s", "reg"),
    ("n140b_lin_head", "n140b_s", "lin"),
]:
    for s in range(3):
        key = f"{prefix}{s}" if hk == "reg" else f"{prefix}{s} [{hk}]"
        plot_rows.append(dict(arm=grp_lbl, seed=f"s{s}", metric="bal-acc-6", value=float(df.loc[key, "bal_acc6"])))
pd.DataFrame(plot_rows).to_csv(HERE + "/BSCCM_n140_plot.csv", index=False)

print("=== N140 6-LINEAGE & MARKER ALIGNMENT SUMMARY ===")
cols_show = ["bal_acc6", "pair_mean", "pair_min", "own_mean", "own_min", "T_vs_B", "slide_ctrl", "rec_T", "rec_B", "rec_NK", "rec_Baso/pDC", "min8", "mean8", "GOAL"]
print(df[cols_show].round(4).to_string())
print("\n=== N140 3-SEED MEAN +- SD ===")
for col in ("bal_acc6", "pair_mean", "pair_min", "own_mean", "own_min", "T_vs_B", "rec_B", "rec_Baso/pDC", "mean8", "min8"):
    print(f"  {col:12s}: n137a={sdf.loc['n137a_reg_3s [reg]', col+'_mean']:.4f}+-{sdf.loc['n137a_reg_3s [reg]', col+'_sd']:.4f} | "
          f"A[lin]={sdf.loc['n140a_lin_3s [lin]', col+'_mean']:.4f}+-{sdf.loc['n140a_lin_3s [lin]', col+'_sd']:.4f} | "
          f"B[lin]={sdf.loc['n140b_ext_3s [lin]', col+'_mean']:.4f}+-{sdf.loc['n140b_ext_3s [lin]', col+'_sd']:.4f}")
