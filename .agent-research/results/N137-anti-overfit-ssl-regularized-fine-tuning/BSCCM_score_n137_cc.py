"""Origin: cc (Claude Code, 2026-12-09) - N137 pre-registered 3-seed scorer.
Purpose: Score N137 Arm A (reg: drop_path 0.3 + led_drop 0.2 + flat-field FFT rad=2 + slide_coral 0.02 + EMA)
and Arm B (reg + pure within-FOV centered MSE wf_gar 0.30, wf_cos 0.0, fov_batch 32) across 3 seeds
against paired 3-seed plain control (ctrl_b400_3s), E14-wcls0, and Plain-5.
Also reports epoch 6->10 overfitting delta across all 6 runs per arm, within-FOV min8/mean8,
residual r vs E14-wcls0, and ensemble additions.
Writes BSCCM_n137_scores.csv, BSCCM_n137_per_marker.csv, BSCCM_n137_seeds.csv, BSCCM_n137_plot.csv.
"""
import glob, json, os, numpy as np, pandas as pd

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
ARMA_SEEDS = [
    ("n137a_reg_s0_b10", "n137a_reg_s0_b01"),
    ("n137a_reg_s1_b10", "n137a_reg_s1_b01"),
    ("n137a_reg_s2_b10", "n137a_reg_s2_b01"),
]
ARMB_SEEDS = [
    ("n137b_reg_wfcmse_s0_b10", "n137b_reg_wfcmse_s0_b01"),
    ("n137b_reg_wfcmse_s1_b10", "n137b_reg_wfcmse_s1_b01"),
    ("n137b_reg_wfcmse_s2_b10", "n137b_reg_wfcmse_s2_b01"),
]

preds = {"b10": {}, "b01": {}}
Gs = {}
for d in ("b10", "b01"):
    mem, G = e14(d); Gs[d] = G
    preds[d]["E14-wcls0"] = np.mean(list(mem.values()), 0)
    preds[d]["Plain-5"] = np.mean([mem[k] for k in PLAIN5], 0)
    for tag, slist in [("ctrl", CTRL_SEEDS), ("n137a", ARMA_SEEDS), ("n137b", ARMB_SEEDS)]:
        ps = []
        for s, (r10, r01) in enumerate(slist):
            z = load_run(r10 if d == "b10" else r01); assert np.array_equal(z["G"], G)
            preds[d][f"{tag}_s{s}"] = z["P"]; ps.append(z["P"])
        preds[d][f"{tag}_ens3"] = np.mean(ps, 0)
    preds[d]["n137a + n137b"] = 0.5 * (preds[d]["n137a_ens3"] + preds[d]["n137b_ens3"])
    preds[d]["E14-wcls0 + n137a"] = np.mean(list(mem.values()) + [preds[d]["n137a_ens3"]], 0)
    preds[d]["E14-wcls0 + n137b"] = np.mean(list(mem.values()) + [preds[d]["n137b_ens3"]], 0)
    preds[d]["Plain-5 + n137a"] = np.mean([mem[k] for k in PLAIN5] + [preds[d]["n137a_ens3"]], 0)
    preds[d]["Plain-5 + n137b"] = np.mean([mem[k] for k in PLAIN5] + [preds[d]["n137b_ens3"]], 0)
    preds[d]["Plain-5 + n137a + n137b"] = np.mean([mem[k] for k in PLAIN5] + [preds[d]["n137a_ens3"], preds[d]["n137b_ens3"]], 0)
    preds[d]["Plain-5(cnxb4->n137a)"] = np.mean([preds[d]["n137a_ens3"] if k == "n110_cnxb4_plain" else mem[k] for k in PLAIN5], 0)
    preds[d]["Plain-5(cnxb4->n137b)"] = np.mean([preds[d]["n137b_ens3"] if k == "n110_cnxb4_plain" else mem[k] for k in PLAIN5], 0)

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
        resid_r_E14=rr, **pmm,
        CD19_b10=pm10["CD19"], CD19_b01=pm01["CD19"],
        CD123_b10=pm10["CD123"], CD123_b01=pm01["CD123"],
        HLADR_b10=pm10["HLA-DR"], HLADR_b01=pm01["HLA-DR"],
    ))
    for m in SINGLE8:
        pm_rows.append(dict(arm=arm, marker=m, b10=pm10[m], b01=pm01[m], mean=pmm[m], wf_b10=wf10[m], wf_b01=wf01[m], wf_mean=wfm[m]))

df = pd.DataFrame(rows).set_index("arm")
pmd = pd.DataFrame(pm_rows)
df.to_csv(HERE + "/BSCCM_n137_scores.csv")
pmd.to_csv(HERE + "/BSCCM_n137_per_marker.csv", index=False)

seed_stats = []
for grp, prefix in [("ctrl_b400_3s", "ctrl_s"), ("n137a_reg_3s", "n137a_s"), ("n137b_wfcmse_3s", "n137b_s")]:
    sub = df.loc[[f"{prefix}{s}" for s in range(3)]]
    rec = {"group": grp}
    for col in ("GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "CD19", "CD56", "HLA-DR", "CD123", "CD45", "CD3", "CD14", "CD16"):
        rec[col + "_mean"] = float(sub[col].mean())
        rec[col + "_sd"] = float(sub[col].std(ddof=1))
    seed_stats.append(rec)
sdf = pd.DataFrame(seed_stats).set_index("group")
sdf.to_csv(HERE + "/BSCCM_n137_seeds.csv")

# Overfitting check: mean(ep10 - max(ep6..ep8)) across the 6 runs per arm
print("=== EPOCH 6-8 PEAK -> EP 10 OVERFITTING DELTA (positive = still improving) ===")
for tag, slist in [("ctrl", CTRL_SEEDS), ("n137a", ARMA_SEEDS), ("n137b", ARMB_SEEDS)]:
    deltas_m, deltas_h = [], []
    for r10, r01 in slist:
        for rn in (r10, r01):
            lg = json.load(open(f"{W}/runs/{rn}/result.json"))["log"]
            m68 = max(e["r_mean_markers_valid"] for e in lg[5:8])
            h68 = max(e.get("r/single:HLA-DR", 0) for e in lg[5:8])
            deltas_m.append(lg[-1]["r_mean_markers_valid"] - m68)
            deltas_h.append(lg[-1].get("r/single:HLA-DR", 0) - h68)
    print(f"  {tag:6s}: mean_delta(ep10-peak68)={np.mean(deltas_m):+.4f}, HLADR_delta(ep10-peak68)={np.mean(deltas_h):+.4f}")

plot_arms = ["E14-wcls0", "Plain-5", "ctrl_ens3", "n137a_ens3", "n137b_ens3", "n137a + n137b", "Plain-5 + n137a + n137b"]
prows = []
for arm in plot_arms:
    for _, row in pmd[pmd["arm"] == arm].iterrows():
        prows.append(dict(arm=arm, seed=row["marker"], metric="per-marker-r", value=row["mean"]))
pd.DataFrame(prows).to_csv(HERE + "/BSCCM_n137_plot.csv", index=False)

print("\n=== N137 ALL ARMS ===")
print(df[["GOAL", "min8", "mean8", "n_ge_80", "wf_min8", "wf_mean8", "CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "resid_r_E14"]].round(4).to_string())
print("\n=== N137 3-SEED MEAN +- SD ===")
for col in ("GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "CD19", "CD56", "HLA-DR", "CD123", "CD45", "CD3"):
    cm, cs = sdf.loc["ctrl_b400_3s", col + "_mean"], sdf.loc["ctrl_b400_3s", col + "_sd"]
    am, as_ = sdf.loc["n137a_reg_3s", col + "_mean"], sdf.loc["n137a_reg_3s", col + "_sd"]
    bm, bs = sdf.loc["n137b_wfcmse_3s", col + "_mean"], sdf.loc["n137b_wfcmse_3s", col + "_sd"]
    print(f"  {col:9s}: ctrl={cm:.4f}+-{cs:.4f} | A={am:.4f}+-{as_:.4f} ({am-cm:+.4f}) | B={bm:.4f}+-{bs:.4f} ({bm-cm:+.4f})")

for tag, grp, ens in [("Arm A (reg)", "n137a_reg_3s", "n137a_ens3"), ("Arm B (reg+wfcmse)", "n137b_wfcmse_3s", "n137b_ens3")]:
    m8 = sdf.loc[grp, "min8_mean"]; e8 = df.loc[ens, "min8"]
    mn8 = sdf.loc[grp, "mean8_mean"]; hla = sdf.loc[grp, "HLA-DR_mean"]
    ok = (m8 > 0.411) and (e8 > 0.4280) and (mn8 >= 0.6602 + 0.005) and (hla >= 0.4605 + 0.015)
    print(f"PRIMARY {tag}: 3s_min8={m8:.4f} (>0.411:{m8>0.411}), ens3_min8={e8:.4f} (>0.4280:{e8>0.4280}), 3s_mean8={mn8:.4f} (+{mn8-0.6602:.4f}), 3s_HLADR={hla:.4f} (+{hla-0.4605:.4f}) -> {'IMPROVED' if ok else 'NOT_FULL_PASS'}")
