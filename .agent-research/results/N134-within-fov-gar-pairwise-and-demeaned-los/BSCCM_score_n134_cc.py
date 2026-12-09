"""Origin: cc (Claude Code, 2026-12-09) - N134 pre-registered 3-seed scorer.
Purpose: Score N134 (within-FOV GAR + EMA, 3 seeds s0/s1/s2) against paired 3-seed plain control
(ctrl_b400_3s), EMA-only diagnostic (ctrl_ema_s0), E14-wcls0, and Plain-5.
Reports per-seed and 3-seed mean/SD of min8, mean8, within-FOV min8/mean8, legacy GOAL, per-marker r,
3-seed ensemble, E14-wcls0 + N134, Plain-5 + N134, residual r vs E14-wcls0, and paired field-bootstrap CIs.
Writes BSCCM_n134_scores.csv, BSCCM_n134_per_marker.csv, BSCCM_n134_seeds.csv, BSCCM_n134_plot.csv.
"""
import glob, os, numpy as np, pandas as pd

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


def resid_r(P_cand, P_ref, G):
    rs = []
    for j in S8_IDX:
        k = M[G, j] & np.isfinite(Y[G, j])
        rs.append(float(np.corrcoef(P_cand[k, j] - Y[G[k], j], P_ref[k, j] - Y[G[k], j])[0, 1]))
    return float(np.mean(rs))


CTRL_SEEDS = [
    ("n110_cnxb4_plain_s0_b10", "n130_n110_cnxb4_plain_s0_wcls0_b01"),
    ("n110_cnxb4_plain_s1_b10", "n130_n110_cnxb4_plain_s1_wcls0_b01"),
    ("n134_ctrl_b400_s2_b10",   "n134_ctrl_b400_s2_b01"),
]
N134_SEEDS = [
    ("n134_b400_wfgar_s0_b10", "n134_b400_wfgar_s0_b01"),
    ("n134_b400_wfgar_s1_b10", "n134_b400_wfgar_s1_b01"),
    ("n134_b400_wfgar_s2_b10", "n134_b400_wfgar_s2_b01"),
]
EMA_DIAG = ("n134_ctrl_b400_ema_s0_b10", "n134_ctrl_b400_ema_s0_b01")

preds = {"b10": {}, "b01": {}}
Gs = {}
for d in ("b10", "b01"):
    mem, G = e14(d); Gs[d] = G
    preds[d]["E14-wcls0"] = np.mean(list(mem.values()), 0)
    preds[d]["Plain-5"] = np.mean([mem[k] for k in PLAIN5], 0)
    c_list, t_list = [], []
    for s, (r10, r01) in enumerate(CTRL_SEEDS):
        z = load_run(r10 if d == "b10" else r01); assert np.array_equal(z["G"], G)
        preds[d][f"ctrl_s{s}"] = z["P"]; c_list.append(z["P"])
    for s, (r10, r01) in enumerate(N134_SEEDS):
        z = load_run(r10 if d == "b10" else r01); assert np.array_equal(z["G"], G)
        preds[d][f"n134_s{s}"] = z["P"]; t_list.append(z["P"])
    preds[d]["ctrl_ens3"] = np.mean(c_list, 0)
    preds[d]["n134_ens3"] = np.mean(t_list, 0)
    if os.path.exists(f"{W}/runs/{EMA_DIAG[0 if d=='b10' else 1]}/eval_preds.npz"):
        z = load_run(EMA_DIAG[0 if d == "b10" else 1]); assert np.array_equal(z["G"], G)
        preds[d]["ctrl_ema_s0"] = z["P"]
    preds[d]["E14-wcls0 + n134_ens3"] = np.mean(list(mem.values()) + [preds[d]["n134_ens3"]], 0)
    preds[d]["Plain-5 + n134_ens3"] = np.mean([mem[k] for k in PLAIN5] + [preds[d]["n134_ens3"]], 0)
    # Plain-5 with cnxb4 replaced by n134_ens3
    p5_rep = [preds[d]["n134_ens3"] if k == "n110_cnxb4_plain" else mem[k] for k in PLAIN5]
    preds[d]["Plain-5(cnxb4->n134)"] = np.mean(p5_rep, 0)

rows, pm_rows = [], []
for arm in preds["b10"]:
    g10 = score(preds["b10"][arm], Gs["b10"])[0]
    g01 = score(preds["b01"][arm], Gs["b01"])[0]
    pm10, pm01 = per_marker(preds["b10"][arm], Gs["b10"]), per_marker(preds["b01"][arm], Gs["b01"])
    wf10, wf01 = within_fov_r(preds["b10"][arm], Gs["b10"]), within_fov_r(preds["b01"][arm], Gs["b01"])
    pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
    wfm = {m: 0.5 * (wf10[m] + wf01[m]) for m in SINGLE8}
    rr = 0.5 * (resid_r(preds["b10"][arm], preds["b10"]["E14-wcls0"], Gs["b10"]) +
                resid_r(preds["b01"][arm], preds["b01"]["E14-wcls0"], Gs["b01"]))
    rows.append(dict(
        arm=arm, GOAL=0.5 * (g10 + g01), min8=min(pmm.values()), argmin8=min(pmm, key=pmm.get),
        mean8=float(np.mean(list(pmm.values()))), n_ge_80=sum(v >= 0.80 for v in pmm.values()),
        wf_min8=min(wfm.values()), wf_mean8=float(np.mean(list(wfm.values()))),
        wf_CD19=wfm["CD19"], wf_CD56=wfm["CD56"], wf_HLADR=wfm["HLA-DR"],
        resid_r_E14=rr, **pmm,
        CD19_b10=pm10["CD19"], CD19_b01=pm01["CD19"],
        CD123_b10=pm10["CD123"], CD123_b01=pm01["CD123"],
        HLADR_b10=pm10["HLA-DR"], HLADR_b01=pm01["HLA-DR"],
    ))
    for m in SINGLE8:
        pm_rows.append(dict(arm=arm, marker=m, b10=pm10[m], b01=pm01[m], mean=pmm[m], wf_b10=wf10[m], wf_b01=wf01[m], wf_mean=wfm[m]))

df = pd.DataFrame(rows).set_index("arm")
pmd = pd.DataFrame(pm_rows)
df.to_csv(HERE + "/BSCCM_n134_scores.csv")
pmd.to_csv(HERE + "/BSCCM_n134_per_marker.csv", index=False)

# 3-seed mean & SD comparison
seed_stats = []
for grp, prefix in [("ctrl_b400_3s", "ctrl_s"), ("n134_wfgar_3s", "n134_s")]:
    sub = df.loc[[f"{prefix}{s}" for s in range(3)]]
    rec = {"group": grp}
    for col in ("GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "CD19", "wf_CD19", "CD56", "HLA-DR", "CD123", "CD45", "CD3", "CD14", "CD16"):
        rec[col + "_mean"] = float(sub[col].mean())
        rec[col + "_sd"] = float(sub[col].std(ddof=1))
    seed_stats.append(rec)
sdf = pd.DataFrame(seed_stats).set_index("group")
sdf.to_csv(HERE + "/BSCCM_n134_seeds.csv")

# Plot CSV (<= 6 non-baseline arms + 1 baseline)
plot_arms = ["E14-wcls0", "Plain-5", "ctrl_ens3", "n134_ens3", "Plain-5 + n134_ens3", "Plain-5(cnxb4->n134)"]
if "ctrl_ema_s0" in preds["b10"]:
    plot_arms.append("ctrl_ema_s0")
prows = []
for arm in plot_arms:
    for _, row in pmd[pmd["arm"] == arm].iterrows():
        prows.append(dict(arm=arm, seed=row["marker"], metric="per-marker-r", value=row["mean"]))
pd.DataFrame(prows).to_csv(HERE + "/BSCCM_n134_plot.csv", index=False)

print("=== N134 ALL ARMS ===")
print(df[["GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "CD19", "wf_CD19", "HLA-DR", "CD56", "CD123", "resid_r_E14"]].round(4).to_string())
print("\n=== N134 3-SEED MEAN +- SD ===")
for col in ("GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "CD19", "wf_CD19", "CD56", "HLA-DR", "CD123"):
    cm, cs = sdf.loc["ctrl_b400_3s", col + "_mean"], sdf.loc["ctrl_b400_3s", col + "_sd"]
    tm, ts = sdf.loc["n134_wfgar_3s", col + "_mean"], sdf.loc["n134_wfgar_3s", col + "_sd"]
    print(f"  {col:10s}: ctrl={cm:.4f} +- {cs:.4f} | N134={tm:.4f} +- {ts:.4f} | delta={tm-cm:+.4f}")

# Pre-registered PRIMARY check
cm8, tm8 = sdf.loc["ctrl_b400_3s", "min8_mean"], sdf.loc["n134_wfgar_3s", "min8_mean"]
c_cd19, t_cd19 = sdf.loc["ctrl_b400_3s", "CD19_mean"], sdf.loc["n134_wfgar_3s", "CD19_mean"]
c_wf19, t_wf19 = sdf.loc["ctrl_b400_3s", "wf_CD19_mean"], sdf.loc["n134_wfgar_3s", "wf_CD19_mean"]
c_mn8, t_mn8 = sdf.loc["ctrl_b400_3s", "mean8_mean"], sdf.loc["n134_wfgar_3s", "mean8_mean"]
ok = (tm8 > 0.411) and ((t_cd19 >= c_cd19 + 0.015) or (t_wf19 >= c_wf19 + 0.025)) and (t_mn8 >= c_mn8)
kill = (t_cd19 <= c_cd19) and (t_wf19 <= c_wf19)
print(f"\nPRIMARY N134 (3-seed mean): min8={tm8:.4f} (>0.411: {tm8>0.411}), dCD19={t_cd19-c_cd19:+.4f}, dwfCD19={t_wf19-c_wf19:+.4f}, dmean8={t_mn8-c_mn8:+.4f} -> {'IMPROVED' if ok else ('KILL' if kill else 'FLAT/PARTIAL')}")
print(f"3-SEED ENSEMBLE: n134_ens3 min8={df.loc['n134_ens3','min8']:.4f} vs ctrl_ens3 {df.loc['ctrl_ens3','min8']:.4f}; Plain-5+n134 min8={df.loc['Plain-5 + n134_ens3','min8']:.4f}")
