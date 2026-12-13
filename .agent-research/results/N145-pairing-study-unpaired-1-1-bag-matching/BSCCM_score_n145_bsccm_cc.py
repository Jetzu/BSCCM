"""Origin: cc (Claude Code, 2026-12-13) - N145 Scenario A & B1 BSCCM pairing study scorer.
Purpose: Score all 7 Scenario A bag sizes (1, 4, 16, fov, 64, 256, slide) + Scenario B1 (disjoint)
on BSCCM single-marker Pearson r (min8, mean8, GOAL, per-marker b10/b01/mean), exact Helma 6-lineage
confusion matrices (summed + b10 + b01 + MEAN_6), and uncensored 6-lineage separability (bal_z, pair_mean).
Checks BOTH pre-registered gates:
  1. bag1 vs ctrl_b400 (|min8 - 0.3836| <= 0.035 and |mean8 - 0.6613| <= 0.015).
  2. Scenario B2 trigger: bagfov_mean8 >= 0.80 * bag1_mean8.
Writes BSCCM_n145_bsccm_{scores,per_marker,confusion,recalls,plot}.csv.
"""
import glob
import itertools
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from bsccm.lineage import gmm_valley_threshold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from BSCCM_initial_confusion_cc import LINEAGES, compute_helma_cm

RES = os.path.dirname(HERE)
P85 = glob.glob(RES + "/N085-*/n085_score.py")[0]
src = open(P85).read()
src = src[: src.index("SETS = {")]
ns = {}
exec(compile(src, P85, "exec"), ns)
W, Y, M, names, score = ns["W"], ns["Y"], ns["M"], [str(x) for x in ns["names"]], ns["score"]

SINGLE8 = ["CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3"]
S8_IDX = [names.index("single:" + m) for m in SINGLE8]
BS_LIN = [(nm, mk) for nm, mk, _ in LINEAGES]
LIN_NAMES = [nm for nm, _ in BS_LIN]
LIN_COLS = [names.index("single:" + mk) for _, mk in BS_LIN]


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


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def prauc(a, b):
    return float(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


ARMS = [
    ("ctrl_s2", "n134_ctrl_b400_s2_b10", "n134_ctrl_b400_s2_b01", "Paired ctrl"),
    ("bag1", "n145_bag1_b10", "n145_bag1_b01", "Bag 1 (paired)"),
    ("bag4", "n145_bag4_b10", "n145_bag4_b01", "Bag 4"),
    ("bag16", "n145_bag16_b10", "n145_bag16_b01", "Bag 16"),
    ("bagfov", "n145_bagfov_b10", "n145_bagfov_b01", "Bag FOV (~8)"),
    ("bag64", "n145_bag64_b10", "n145_bag64_b01", "Bag 64"),
    ("bag256", "n145_bag256_b10", "n145_bag256_b01", "Bag 256"),
    ("bagslide", "n145_bagslide_b10", "n145_bagslide_b01", "Bag slide (~26k)"),
    ("b1disjoint", "n145_b1disjoint_b10", "n145_b1disjoint_b01", "B1 disjoint (1:2)"),
]


def main():
    gates_unc = {}
    Gs = {}
    score_rows, pm_rows, cm_rows, rec_rows = [], [], [], []

    # Load G and uncensored thresholds from first arm
    for d in ("b10", "b01"):
        z0 = load_run(ARMS[0][1] if d == "b10" else ARMS[0][2])
        G = z0["G"]
        Gs[d] = G
        pos_u, neg_u = {}, {}
        for nm, mk in BS_LIN:
            j = names.index("single:" + mk)
            s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
            y = Y[G[s], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos_u[nm], neg_u[nm] = s[y > tu], s[y <= tu]
        gates_unc[d] = (pos_u, neg_u)

    for arm, r10, r01, label in ARMS:
        z10, z01 = load_run(r10), load_run(r01)
        assert np.array_equal(z10["G"], Gs["b10"]) and np.array_equal(z01["G"], Gs["b01"])
        preds = {"b10": (z10["G"], z10["P"].astype(np.float64)), "b01": (z01["G"], z01["P"].astype(np.float64))}

        g10, g01 = score(preds["b10"][1], Gs["b10"])[0], score(preds["b01"][1], Gs["b01"])[0]
        pm10, pm01 = per_marker(preds["b10"][1], Gs["b10"]), per_marker(preds["b01"][1], Gs["b01"])
        pmm = {m: 0.5 * (pm10[m] + pm01[m]) for m in SINGLE8}
        min8_b10, min8_b01 = min(pm10.values()), min(pm01.values())
        mean8_b10, mean8_b01 = float(np.mean(list(pm10.values()))), float(np.mean(list(pm01.values())))

        helma = compute_helma_cm(preds, Y, M, names)
        for split_tag, c_mat, n_vec in (
            ("summed", helma["counts_total"], helma["n_total"]),
            ("b10", helma["dirs"]["b10"]["counts"], helma["dirs"]["b10"]["n"]),
            ("b01", helma["dirs"]["b01"]["counts"], helma["dirs"]["b01"]["n"]),
        ):
            pct = 100.0 * c_mat / np.maximum(n_vec[:, None], 1)
            for i, lt in enumerate(LIN_NAMES):
                for j, lp in enumerate(LIN_NAMES):
                    cm_rows.append(dict(
                        arm=arm, label=label, split=split_tag, truth=lt, predicted=lp,
                        count=int(c_mat[i, j]), n_row=int(n_vec[i]), row_pct=float(pct[i, j]),
                    ))
        for i, lt in enumerate(LIN_NAMES):
            rec_rows.append(dict(
                arm=arm, label=label, lineage=lt,
                recall_b10=float(helma["dirs"]["b10"]["recall"][i]),
                recall_b01=float(helma["dirs"]["b01"]["recall"][i]),
                recall_sum=float(helma["recall_total"][i]),
            ))
        rec_rows.append(dict(
            arm=arm, label=label, lineage="MEAN_6",
            recall_b10=float(helma["dirs"]["b10"]["mean_recall"]),
            recall_b01=float(helma["dirs"]["b01"]["mean_recall"]),
            recall_sum=float(helma["mean_recall_total"]),
        ))

        pair_m, bal_z, ap_m = [], [], []
        for d in ("b10", "b01"):
            S = preds[d][1][:, LIN_COLS]
            Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
            pos, neg = gates_unc[d]
            ap_m.append(float(np.mean([prauc(S[pos[nm], i], S[neg[nm], i]) for i, nm in enumerate(LIN_NAMES)])))
            prs = [auc((Z[:, i] - Z[:, j])[pos[na]], (Z[:, i] - Z[:, j])[pos[nb]])
                   for (i, na), (j, nb) in itertools.combinations(list(enumerate(LIN_NAMES)), 2)]
            pair_m.append(float(np.mean(prs)))
            y_true = np.concatenate([np.full(len(pos[nm]), i) for i, nm in enumerate(LIN_NAMES)])
            idx_all = np.concatenate([pos[nm] for nm in LIN_NAMES])
            bal_z.append(float(balanced_accuracy_score(y_true, np.argmax(Z[idx_all], axis=1))))

        score_rows.append(dict(
            arm=arm, label=label,
            min8=min(pmm.values()), min8_b10=min8_b10, min8_b01=min8_b01,
            mean8=float(np.mean(list(pmm.values()))), mean8_b10=mean8_b10, mean8_b01=mean8_b01,
            GOAL=0.5 * (g10 + g01), GOAL_b10=g10, GOAL_b01=g01,
            helma_rec_sum=float(helma["mean_recall_total"]),
            helma_rec_b10=float(helma["dirs"]["b10"]["mean_recall"]),
            helma_rec_b01=float(helma["dirs"]["b01"]["mean_recall"]),
            bal_z=float(np.mean(bal_z)), macro_prauc=float(np.mean(ap_m)), pair_mean=float(np.mean(pair_m)),
            **pmm,
        ))
        for mk in SINGLE8:
            pm_rows.append(dict(arm=arm, label=label, marker=mk, r=pmm[mk], r_b10=pm10[mk], r_b01=pm01[mk]))

    df = pd.DataFrame(score_rows).set_index("arm")
    df.to_csv(HERE + "/BSCCM_n145_bsccm_scores.csv")
    pd.DataFrame(pm_rows).to_csv(HERE + "/BSCCM_n145_bsccm_per_marker.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(HERE + "/BSCCM_n145_bsccm_confusion.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(HERE + "/BSCCM_n145_bsccm_recalls.csv", index=False)

    plot_rows = [dict(arm=a, value=float(df.loc[a, "mean8"])) for a, *_ in ARMS if a != "ctrl_s2"]
    pd.DataFrame(plot_rows).to_csv(HERE + "/BSCCM_n145_bsccm_plot.csv", index=False)

    show = ["min8", "mean8", "GOAL", "helma_rec_sum", "helma_rec_b10", "helma_rec_b01", "bal_z", "pair_mean", "CD19", "CD3", "CD16"]
    print(df[show].round(4).to_string())

    bag1_min8, bag1_mean8 = float(df.loc["bag1", "min8"]), float(df.loc["bag1", "mean8"])
    fov_mean8 = float(df.loc["bagfov", "mean8"])
    fov_ratio = fov_mean8 / max(bag1_mean8, 1e-9)
    ctrl_ok = abs(bag1_min8 - 0.3836) <= 0.035 and abs(bag1_mean8 - 0.6613) <= 0.015
    b2_gate = fov_ratio >= 0.80
    print(f"\nPRE-REG CHECK 1 (bag1 vs ctrl_s0 min8=0.3836, mean8=0.6613): bag1 min8={bag1_min8:.4f}, mean8={bag1_mean8:.4f} -> {'PASS' if ctrl_ok else 'WARN'}")
    print(f"PRE-REG GATE 2 (fov_mean8 >= 0.80 * bag1_mean8): {fov_mean8:.4f} / {bag1_mean8:.4f} = {fov_ratio*100:.1f}% -> {'PASS (RUN B2)' if b2_gate else 'FAIL (SKIP B2)'}")


if __name__ == "__main__":
    main()
