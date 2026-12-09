"""Origin: cc (Claude Code, 2026-12-09) - N135 Stage 1 (0 GPU-h CPU gate).
Purpose: Construct an all-leukocyte 8D cytometry mixture prior from external Cleanet HD PBMC
(7 markers: CD45, CD123, CD19, CD56, CD14, HLA-DR, CD3; NO BM) + S-BIAD452 whole-blood
granulocytes (CD15+ cells), calibrated STRICTLY to BSCCM source-draw marginals (zero test-draw
data), and apply exact closed-form heteroscedastic Gaussian-mixture Bayesian posterior-mean
decoding to E14-wcls0 and Plain-5.
Evaluates the pre-registered N135 Stage 1 gate on b10 and b01.
"""
import glob, json, os, time
import numpy as np
import pandas as pd
import flowio
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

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
CL7 = ["CD45", "CD123", "CD19", "CD56", "CD14", "HLA-DR", "CD3"]
CL7_IN_8 = [SINGLE8.index(m) for m in CL7]
CD16_IN_8 = SINGLE8.index("CD16")
GIDX = [names.index(n) for n in ("grp:CD3/CD19/CD56", "grp:CD16", "single:CD14")]

T = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=False)
BATCH = T["batch"]
SLIDE = T["slide"]
FOV = T["fov"]
HIST = T["hist_row"]


def per_marker_r(P8, G):
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j_glob = S8_IDX[j_loc]
        k = M[G, j_glob] & np.isfinite(Y[G, j_glob])
        out[mk] = float(np.corrcoef(P8[k, j_loc], Y[G[k], j_glob])[0, 1])
    return out


def within_fov_r(P8, G):
    fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
    out = {}
    for j_loc, mk in enumerate(SINGLE8):
        j_glob = S8_IDX[j_loc]
        k = M[G, j_glob] & np.isfinite(Y[G, j_glob])
        p = P8[k, j_loc].astype(np.float64)
        y = Y[G[k], j_glob].astype(np.float64)
        f = fk[k]
        df = pd.DataFrame({"f": f, "p": p, "y": y})
        cnt = df.groupby("f")["y"].transform("count")
        df = df[cnt >= 4]
        pc = df["p"] - df.groupby("f")["p"].transform("mean")
        yc = df["y"] - df.groupby("f")["y"].transform("mean")
        out[mk] = float(np.corrcoef(pc, yc)[0, 1])
    return out


def quantile_map(x_ext, y_src):
    """Map 1D external distribution monotonically to source-draw empirical distribution (strictly inductive)."""
    q_grid = np.linspace(0.002, 0.998, 501)
    q_ext = np.quantile(x_ext, q_grid)
    q_src = np.quantile(y_src, q_grid)
    # Break ties in q_ext minimally for strict monotonicity
    _, uniq_idx = np.unique(q_ext, return_index=True)
    return np.interp(x_ext, q_ext[uniq_idx], q_src[uniq_idx]).astype(np.float64)


def affine_map(x_ext, y_src):
    sd_e = float(np.std(x_ext)) + 1e-8
    return ((x_ext - float(np.mean(x_ext))) / sd_e * float(np.std(y_src)) + float(np.mean(y_src))).astype(np.float64)


def load_cleanet_pbmc(n_sub=80000, seed=135):
    fd = flowio.FlowData(os.path.join(W, "external/cleanet/HD PBMC.fcs"))
    arr = np.reshape(np.asarray(fd.events, np.float32), (-1, fd.channel_count))
    pns = {v["pns"]: int(k) - 1 for k, v in fd.channels.items()}
    cols = [m + "-A" for m in CL7]
    X = np.arcsinh(arr[:, [pns[c] for c in cols]] / 1000.0)
    viab = np.arcsinh(arr[:, pns["Viability-A"]] / 1000.0)
    # Clean viable CD45+ leukocytes (no debris/dead)
    keep = (X[:, 0] > 1.0) & (viab < np.quantile(viab, 0.95)) & np.isfinite(X).all(1)
    X = X[keep]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_sub, len(X)), replace=False)
    return X[idx].astype(np.float64)


def load_sbiad452_gran(n_sub=40000, seed=135):
    z = np.load(os.path.join(W, "external/sbiad452_pack/labels.npz"), allow_pickle=False)
    ifc_names = [str(n) for n in z["names"]]
    Yi = z["Y"].astype(np.float64)
    # Whole-blood granulocytes in S-BIAD452 are CD15+ (bimodal; Otsu / upper mode)
    cd15 = Yi[:, ifc_names.index("CD15")]
    thr = 0.5 * (np.quantile(cd15, 0.25) + np.quantile(cd15, 0.75))
    gran = (cd15 > thr) & np.isfinite(Yi).all(1)
    # Shared markers: CD45, CD19, CD56, CD14, CD3
    shared = ["CD45", "CD19", "CD56", "CD14", "CD3"]
    Xg = Yi[gran][:, [ifc_names.index(m) for m in shared]]
    sig8 = Yi[gran, ifc_names.index("Siglec8")]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xg), size=min(n_sub, len(Xg)), replace=False)
    return Xg[idx], sig8[idx], shared


def build_all_leukocyte_gmm(
    X_pbmc_raw, X_gran_raw, sig8_gran, gran_shared,
    P_src_oof, G_src_oof, align_mode="quantile", k_pbmc=20, k_gran=4, seed=135
):
    """Fit an all-leukocyte 8D full-covariance GMM calibrated STRICTLY to source-draw OOF/labels."""
    # Source-draw lineage proxy from OOF predictions (strictly source draw!)
    cls_src = np.argmax(P_src_oof[:, GIDX], 1)  # 0=lym, 1=gran, 2=mono
    is_gran = cls_src == 1
    is_pbmc = ~is_gran
    pi_gran = float(is_gran.mean())
    pi_pbmc = 1.0 - pi_gran

    map_fn = quantile_map if align_mode == "quantile" else affine_map

    # 1. Calibrate Cleanet 7-marker PBMC to BSCCM source-draw PBMC marginals
    X_pbmc_7 = np.zeros_like(X_pbmc_raw)
    for j7, mk in enumerate(CL7):
        j_glob = names.index("single:" + mk)
        sel = is_pbmc & M[G_src_oof, j_glob] & np.isfinite(Y[G_src_oof, j_glob])
        y_src_m = Y[G_src_oof[sel], j_glob].astype(np.float64)
        X_pbmc_7[:, j7] = map_fn(X_pbmc_raw[:, j7], y_src_m)

    # Fit K_pbmc full-covariance GMM on calibrated Cleanet 7D PBMC
    gmm_pbmc = GaussianMixture(
        n_components=k_pbmc, covariance_type="full", reg_covar=1e-3,
        max_iter=200, random_state=seed, init_params="kmeans"
    ).fit(X_pbmc_7)

    # Embed 7D PBMC GMM into 8D by adding source-draw CD16 conditioned on PBMC
    # (for each PBMC component, assign source-draw Mono vs Lym CD16 distribution based on its CD14 level!)
    j_cd16 = names.index("single:CD16")
    sel_lym_16 = (cls_src == 0) & M[G_src_oof, j_cd16] & np.isfinite(Y[G_src_oof, j_cd16])
    sel_mon_16 = (cls_src == 2) & M[G_src_oof, j_cd16] & np.isfinite(Y[G_src_oof, j_cd16])
    sel_gra_16 = (cls_src == 1) & M[G_src_oof, j_cd16] & np.isfinite(Y[G_src_oof, j_cd16])
    mu16_lym, var16_lym = float(Y[G_src_oof[sel_lym_16], j_cd16].mean()), float(Y[G_src_oof[sel_lym_16], j_cd16].var())
    mu16_mon, var16_mon = float(Y[G_src_oof[sel_mon_16], j_cd16].mean()), float(Y[G_src_oof[sel_mon_16], j_cd16].var())
    mu16_gra, var16_gra = float(Y[G_src_oof[sel_gra_16], j_cd16].mean()), float(Y[G_src_oof[sel_gra_16], j_cd16].var())

    # Source-draw CD14 median split between Lym and Mono
    j_cd14 = names.index("single:CD14")
    mu14_lym = float(Y[G_src_oof[(cls_src == 0) & M[G_src_oof, j_cd14]], j_cd14].mean())
    mu14_mon = float(Y[G_src_oof[(cls_src == 2) & M[G_src_oof, j_cd14]], j_cd14].mean())
    cd14_mid = 0.5 * (mu14_lym + mu14_mon)

    weights, means, covs = [], [], []
    cd14_idx7 = CL7.index("CD14")
    for k in range(k_pbmc):
        mu8 = np.zeros(8, dtype=np.float64)
        cov8 = np.eye(8, dtype=np.float64) * 1e-2
        for a7, a8 in enumerate(CL7_IN_8):
            mu8[a8] = gmm_pbmc.means_[k, a7]
            for b7, b8 in enumerate(CL7_IN_8):
                cov8[a8, b8] = gmm_pbmc.covariances_[k, a7, b7]
        if gmm_pbmc.means_[k, cd14_idx7] > cd14_mid:
            mu8[CD16_IN_8] = mu16_mon
            cov8[CD16_IN_8, CD16_IN_8] = var16_mon + 1e-2
        else:
            mu8[CD16_IN_8] = mu16_lym
            cov8[CD16_IN_8, CD16_IN_8] = var16_lym + 1e-2
        weights.append(pi_pbmc * float(gmm_pbmc.weights_[k]))
        means.append(mu8)
        covs.append(cov8)

    # 2. Granulocyte components from S-BIAD452 CD15+ (calibrated to BSCCM source-draw gran marginals)
    # Include Siglec8 as a clustering cue for Neutrophils vs Eosinophils, then map shared 5 markers + source-draw CD123/CD16/HLA-DR
    X_g5 = np.zeros_like(X_gran_raw)
    for jg, mk in enumerate(gran_shared):
        j_glob = names.index("single:" + mk)
        sel = is_gran & M[G_src_oof, j_glob] & np.isfinite(Y[G_src_oof, j_glob])
        y_src_g = Y[G_src_oof[sel], j_glob].astype(np.float64)
        X_g5[:, jg] = map_fn(X_gran_raw[:, jg], y_src_g)
    sig8_z = (sig8_gran - sig8_gran.mean()) / (sig8_gran.std() + 1e-8)
    gmm_gran = GaussianMixture(
        n_components=k_gran, covariance_type="full", reg_covar=1e-3,
        max_iter=200, random_state=seed, init_params="kmeans"
    ).fit(np.column_stack([X_g5, sig8_z]))

    # Source-draw granulocyte means/vars for markers missing from S-BIAD452 (CD123, CD16, HLA-DR)
    gran_stats = {}
    for mk in SINGLE8:
        j_glob = names.index("single:" + mk)
        sel = is_gran & M[G_src_oof, j_glob] & np.isfinite(Y[G_src_oof, j_glob])
        yv = Y[G_src_oof[sel], j_glob].astype(np.float64)
        gran_stats[mk] = (float(yv.mean()), float(yv.var()))

    g5_in_8 = [SINGLE8.index(m) for m in gran_shared]
    for k in range(k_gran):
        mu8 = np.zeros(8, dtype=np.float64)
        cov8 = np.zeros((8, 8), dtype=np.float64)
        for mk in SINGLE8:
            j8 = SINGLE8.index(mk)
            mu8[j8], cov8[j8, j8] = gran_stats[mk][0], gran_stats[mk][1] + 1e-2
        for a5, a8 in enumerate(g5_in_8):
            mu8[a8] = gmm_gran.means_[k, a5]
            for b5, b8 in enumerate(g5_in_8):
                cov8[a8, b8] = gmm_gran.covariances_[k, a5, b5]
        weights.append(pi_gran * float(gmm_gran.weights_[k]))
        means.append(mu8)
        covs.append(cov8)

    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()
    return weights, np.stack(means, 0), np.stack(covs, 0)


def estimate_source_noise(P_src_oof, G_src_oof):
    """Estimate heteroscedastic LF prediction error variance R = diag(sigma_m^2) strictly on source-draw OOF."""
    sig2 = np.zeros(8, dtype=np.float64)
    r_src = np.zeros(8, dtype=np.float64)
    for j8, mk in enumerate(SINGLE8):
        j_glob = S8_IDX[j8]
        sel = M[G_src_oof, j_glob] & np.isfinite(Y[G_src_oof, j_glob])
        p = P_src_oof[sel, j_glob].astype(np.float64)
        y = Y[G_src_oof[sel], j_glob].astype(np.float64)
        sig2[j8] = float(np.mean((y - p) ** 2))
        r_src[j8] = float(np.corrcoef(p, y)[0, 1])
    return sig2, r_src


def bayes_posterior_mean(Z8, weights, means, covs, sig2, tau=1.0, chunk=4096):
    """Exact closed-form Gaussian-mixture Bayesian posterior mean E[y | z].
    z | y ~ N(y, tau * diag(sig2)), y ~ sum_k pi_k N(mu_k, Sigma_k).
    """
    K_comp, D = means.shape
    R = np.diag(tau * sig2)
    log_pi = np.log(np.maximum(weights, 1e-30))
    # Precompute S_k = Sigma_k + R, S_k^-1, log|S_k|, and Kalman gain K_k = Sigma_k @ S_k^-1
    S_inv = np.empty((K_comp, D, D), dtype=np.float64)
    log_det = np.empty(K_comp, dtype=np.float64)
    K_gain = np.empty((K_comp, D, D), dtype=np.float64)
    for k in range(K_comp):
        S = covs[k] + R
        sign, ld = np.linalg.slogdet(S)
        assert sign > 0, f"non-PD cov at k={k}"
        Si = np.linalg.inv(S)
        S_inv[k] = Si
        log_det[k] = ld
        K_gain[k] = covs[k] @ Si

    N = len(Z8)
    out = np.empty((N, D), dtype=np.float64)
    const = -0.5 * D * np.log(2.0 * np.pi)
    for i0 in range(0, N, chunk):
        z = Z8[i0 : i0 + chunk].astype(np.float64)  # (B, D)
        B = len(z)
        log_w = np.empty((B, K_comp), dtype=np.float64)
        cond_mu = np.empty((B, K_comp, D), dtype=np.float64)
        for k in range(K_comp):
            diff = z - means[k]  # (B, D)
            maha = np.einsum("bi,ij,bj->b", diff, S_inv[k], diff)
            log_w[:, k] = log_pi[k] + const - 0.5 * (log_det[k] + maha)
            cond_mu[:, k, :] = means[k] + diff @ K_gain[k].T
        log_w -= logsumexp(log_w, axis=1, keepdims=True)
        w = np.exp(log_w)  # (B, K)
        out[i0 : i0 + chunk] = np.einsum("bk,bkd->bd", w, cond_mu)
    return out


def main():
    t0 = time.time()
    print("Loading Cleanet HD PBMC (NO BM) and S-BIAD452 CD15+ granulocytes...", flush=True)
    X_pbmc = load_cleanet_pbmc(n_sub=80000, seed=135)
    X_gran, sig8_gran, gran_shared = load_sbiad452_gran(n_sub=40000, seed=135)
    print(f"Loaded Cleanet PBMC {X_pbmc.shape}, S-BIAD452 Gran {X_gran.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Step 1: Fit source-draw GMMs and select align_mode & tau STRICTLY on source-draw OOF!
    oof_rows = []
    gmms = {}
    sig2s = {}
    for d in ("b10", "b01"):
        oof = np.load(os.path.join(W, f"runs/n114_cnxl_plain_s0_ho2_{d}/oof_preds.npz"))
        P_oof, G_oof = oof["P"], oof["G"]
        # Sanity check: OOF rows belong strictly to source draw!
        src_draw = 1 if d == "b10" else 0
        assert (BATCH[G_oof] == src_draw).all(), f"OOF draw leakage in {d}!"
        sig2, r_src = estimate_source_noise(P_oof, G_oof)
        sig2s[d] = sig2
        print(f"\n[{d}] source-draw OOF (draw {src_draw}, n={len(G_oof)}): r_src=" +
              ", ".join(f"{m}:{r:.3f}" for m, r in zip(SINGLE8, r_src)))
        print(f"[{d}] source-draw sig2: " + ", ".join(f"{m}:{s:.3f}" for m, s in zip(SINGLE8, sig2)))

        base_oof = per_marker_r(P_oof[:, S8_IDX], G_oof)
        oof_rows.append(dict(dir=d, align="raw", tau=0.0, min8=min(base_oof.values()),
                             mean8=float(np.mean(list(base_oof.values()))), **base_oof))

        for align in ("quantile", "affine"):
            w, mu, cov = build_all_leukocyte_gmm(
                X_pbmc, X_gran, sig8_gran, gran_shared, P_oof, G_oof,
                align_mode=align, k_pbmc=20, k_gran=4, seed=135
            )
            gmms[(d, align)] = (w, mu, cov)
            for tau in (0.5, 1.0, 2.0, 4.0):
                Pb = bayes_posterior_mean(P_oof[:, S8_IDX], w, mu, cov, sig2, tau=tau)
                pm = per_marker_r(Pb, G_oof)
                oof_rows.append(dict(dir=d, align=align, tau=tau, min8=min(pm.values()),
                                     mean8=float(np.mean(list(pm.values()))), **pm))

    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(os.path.join(HERE, "BSCCM_n135_oof_selection.csv"), index=False)
    print("\n=== SOURCE-DRAW OOF SELECTION (zero test-draw data) ===")
    oof_mean = oof_df.groupby(["align", "tau"])[["min8", "mean8", "HLA-DR", "CD19", "CD56", "CD123"]].mean()
    print(oof_mean.round(4).to_string())

    # Pick locked (align, tau) strictly maximizing source-OOF mean8 (tie-break min8)
    cand = oof_mean.drop(index=("raw", 0.0))
    best_align, best_tau = cand["mean8"].idxmax()
    print(f"\nLocked source-OOF choice: align={best_align}, tau={best_tau} (OOF mean8={cand.loc[(best_align, best_tau), 'mean8']:.4f} vs raw {oof_mean.loc[('raw', 0.0), 'mean8']:.4f})")

    # Step 2: Evaluate locked decoder + clean ablation grid (tau=1.0 default prior + source-locked) on HELD-OUT TEST DRAW
    # for both E14-wcls0 and Plain-5!
    test_rows = []
    pm_rows = []
    for base_name in ("E14-wcls0", "Plain-5"):
        configs = [("raw", None, None), (f"Bayes_locked({best_align},t={best_tau})", best_align, best_tau)]
        if (best_align, best_tau) != ("quantile", 1.0):
            configs.append(("Bayes_default(quantile,t=1.0)", "quantile", 1.0))
        if (best_align, best_tau) != ("affine", 1.0):
            configs.append(("Bayes_affine(t=1.0)", "affine", 1.0))
        # Also evaluate HLA-DR-only replacement (keeps other 7 markers identical, tests all-leukocyte HLA-DR mechanism!)
        configs.append((f"Bayes_HLADR_only({best_align},t={best_tau})", best_align, best_tau))

        for cfg_name, align, tau in configs:
            full_name = f"{base_name} | {cfg_name}"
            res_d = {}
            wf_d = {}
            goal_d = {}
            for d in ("b10", "b01"):
                mem, G = e14(d)
                P_base = np.mean(list(mem.values()), 0) if base_name == "E14-wcls0" else np.mean([mem[k] for k in PLAIN5], 0)
                P_use = P_base.copy()
                if align is not None:
                    w, mu, cov = gmms[(d, align)]
                    Pb = bayes_posterior_mean(P_base[:, S8_IDX], w, mu, cov, sig2s[d], tau=tau)
                    if "HLADR_only" in cfg_name:
                        j_h = SINGLE8.index("HLA-DR")
                        P_use[:, S8_IDX[j_h]] = Pb[:, j_h]
                    else:
                        P_use[:, S8_IDX] = Pb
                res_d[d] = per_marker_r(P_use[:, S8_IDX], G)
                wf_d[d] = within_fov_r(P_use[:, S8_IDX], G)
                goal_d[d] = score(P_use, G)[0]
            pmm = {m: 0.5 * (res_d["b10"][m] + res_d["b01"][m]) for m in SINGLE8}
            wfm = {m: 0.5 * (wf_d["b10"][m] + wf_d["b01"][m]) for m in SINGLE8}
            test_rows.append(dict(
                arm=full_name,
                GOAL=0.5 * (goal_d["b10"] + goal_d["b01"]),
                min8=min(pmm.values()),
                argmin8=min(pmm, key=pmm.get),
                mean8=float(np.mean(list(pmm.values()))),
                wf_min8=min(wfm.values()),
                wf_mean8=float(np.mean(list(wfm.values()))),
                HLA_DR_b10=res_d["b10"]["HLA-DR"],
                HLA_DR_b01=res_d["b01"]["HLA-DR"],
                HLA_DR=pmm["HLA-DR"],
                CD19_b10=res_d["b10"]["CD19"],
                CD19_b01=res_d["b01"]["CD19"],
                CD19=pmm["CD19"],
                CD56=pmm["CD56"],
                CD123=pmm["CD123"],
                CD45=pmm["CD45"],
                CD3=pmm["CD3"],
                CD14=pmm["CD14"],
                CD16=pmm["CD16"],
            ))
            for m in SINGLE8:
                pm_rows.append(dict(arm=full_name, marker=m, b10=res_d["b10"][m], b01=res_d["b01"][m], mean=pmm[m], wf_mean=wfm[m]))

    tdf = pd.DataFrame(test_rows).set_index("arm")
    pmdf = pd.DataFrame(pm_rows)
    tdf.to_csv(os.path.join(HERE, "BSCCM_n135_stage1_scores.csv"))
    pmdf.to_csv(os.path.join(HERE, "BSCCM_n135_stage1_per_marker.csv"), index=False)

    print("\n=== N135 STAGE 1 HELD-OUT TEST RESULTS ===")
    print(tdf[["GOAL", "min8", "mean8", "wf_min8", "wf_mean8", "HLA_DR_b10", "HLA_DR_b01", "HLA_DR", "CD19", "CD56", "CD123"]].round(4).to_string())

    # Check pre-registered Stage 1 gate on E14-wcls0 locked arm
    b0 = tdf.loc["E14-wcls0 | raw"]
    b1 = tdf.loc[f"E14-wcls0 | Bayes_locked({best_align},t={best_tau})"]
    ok_hla = (b1["HLA_DR_b10"] - b0["HLA_DR_b10"] > 0.025) and (b1["HLA_DR_b01"] - b0["HLA_DR_b01"] > 0.025)
    ok_cd19 = (b1["CD19"] - b0["CD19"]) >= -0.005
    ok_mean8 = (b1["mean8"] - b0["mean8"]) > 0.005
    print(f"\nSTAGE 1 GATE (E14-wcls0 locked): dHLA_b10={b1['HLA_DR_b10']-b0['HLA_DR_b10']:+.4f}, "
          f"dHLA_b01={b1['HLA_DR_b01']-b0['HLA_DR_b01']:+.4f} (>+0.025 both: {ok_hla}), "
          f"dCD19={b1['CD19']-b0['CD19']:+.4f} (>=-0.005: {ok_cd19}), "
          f"dmean8={b1['mean8']-b0['mean8']:+.4f} (>+0.005: {ok_mean8}) -> "
          f"{'PASS' if (ok_hla and ok_cd19 and ok_mean8) else 'FAIL'}")


if __name__ == "__main__":
    main()
