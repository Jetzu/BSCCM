"""Origin: cc (Claude Code, 2026-12-13) - N145 Part 0: Recreate initial Helma 6-lineage confusion matrix.
Purpose: Compute and deliver the exact Helma-definition 6-lineage confusion matrices for cross-draw E12
  and both-draw N106 (plus E14-wcls0 and ctrl_b400_s0 reference rows), verifying:
  - True lineage = single:<marker> gate-positive cells on test-draw single-stain slide via 2-component GMM
    density valley (random_state=0), raised to max(valley, median + 3 * 1.4826 * MAD) except CD16.
  - Predicted lineage = argmax over 6 outputs after z-scoring each output across ALL split-2 test cells.
  - Counts summed across b10 and b01, rows normalized to 100%, with per-direction recall and row counts.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
WORK = Path(os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm"))
RES = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
RES.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

LINEAGES = [
    ("T", "CD3", "T (CD3)"),
    ("B", "CD19", "B (CD19)"),
    ("NK", "CD56", "NK (CD56)"),
    ("Mono", "CD14", "Mono (CD14)"),
    ("Neutro", "CD16", "Neutro (CD16)"),
    ("Baso/pDC", "CD123", "Baso/pDC (CD123)"),
]


def gmm_valley(x):
    g = GaussianMixture(2, random_state=0).fit(x[:, None])
    mu = np.sort(g.means_.ravel())
    grid = np.linspace(mu[0], mu[1], 400)
    return float(grid[np.argmin(np.exp(g.score_samples(grid[:, None])))])


def true_lineage_indices(G, Y, M, names):
    """Return dict mapping lineage name -> local indices into G for positive single-stain test cells."""
    out = {}
    for lin, mk, _ in LINEAGES:
        c = names.index("single:" + mk)
        s = np.where(M[G, c])[0]
        y = Y[G[s], c]
        thr = gmm_valley(y)
        if mk != "CD16":
            med = float(np.median(y))
            thr = max(thr, med + 3.0 * 1.4826 * float(np.median(np.abs(y - med))))
        out[lin] = (s[y > thr], float(thr), len(s))
    return out


def compute_helma_cm(preds_by_dir, Y, M, names):
    """Compute per-direction and summed 6x6 confusion counts using Helma definition."""
    cols = [names.index("single:" + mk) for _, mk, _ in LINEAGES]
    c_tot = np.zeros((6, 6), dtype=np.int64)
    dir_stats = {}
    for d in ("b10", "b01"):
        G, P = preds_by_dir[d]
        pos_map = true_lineage_indices(G, Y, M, names)
        p6 = P[:, cols].astype(np.float64)
        Z = (p6 - p6.mean(axis=0)) / np.maximum(p6.std(axis=0), 1e-12)
        pred = Z.argmax(axis=1)
        c_dir = np.zeros((6, 6), dtype=np.int64)
        for i, (lin, _, _) in enumerate(LINEAGES):
            pos_idx, _, _ = pos_map[lin]
            for j in range(6):
                c_dir[i, j] = int((pred[pos_idx] == j).sum())
        c_tot += c_dir
        n_row = c_dir.sum(axis=1)
        rec = np.diag(c_dir) / np.maximum(n_row, 1)
        dir_stats[d] = dict(counts=c_dir, n=n_row, recall=rec, mean_recall=float(rec.mean()))
    n_tot = c_tot.sum(axis=1)
    rec_tot = np.diag(c_tot) / np.maximum(n_tot, 1)
    pct_tot = 100.0 * c_tot / np.maximum(n_tot[:, None], 1)
    return dict(
        counts_total=c_tot,
        pct_total=pct_tot,
        n_total=n_tot,
        recall_total=rec_tot,
        mean_recall_total=float(rec_tot.mean()),
        dirs=dir_stats,
    )


def load_ensemble(runs):
    ps = []
    g_ref = None
    for r in runs:
        with np.load(WORK / "runs" / r / "eval_preds.npz") as z:
            g, p = z["G"], z["P"]
            if g_ref is None:
                g_ref = g
            else:
                assert np.array_equal(g, g_ref), f"Row mismatch in {r}"
            ps.append(p.astype(np.float64))
    return g_ref, np.mean(ps, axis=0)


def main():
    with np.load(WORK / "targets_v5cx_v10.npz") as T:
        names = [str(x) for x in T["names"]]
        Y = T["Y"]
        M = T["mask"].astype(bool) & np.isfinite(Y)
        batch = T["batch"]

    df_e12 = pd.read_csv(ROOT / ".agent-research/results/N138-overview-figures-helma-current-lf-marker/data/e12_members.csv")
    e12_preds = {d: load_ensemble(df_e12[df_e12.direction == d]["run"].tolist()) for d in ("b10", "b01")}

    with np.load(WORK / "runs/n106_ref_fov_s0/eval_preds.npz") as z:
        g0, p0 = z["G"], z["P"].astype(np.float64)
    b0 = batch[g0]
    n106_s0 = {"b10": (g0[b0 == 0], p0[b0 == 0]), "b01": (g0[b0 == 1], p0[b0 == 1])}

    g_both, p_both = load_ensemble(["n106_ref_fov_s0", "n106_ref_fov_s1"])
    b_both = batch[g_both]
    n106_2s = {"b10": (g_both[b_both == 0], p_both[b_both == 0]), "b01": (g_both[b_both == 1], p_both[b_both == 1])}

    # E14-wcls0 from N085 + N130 swap (without executing N130 top-level scoring)
    os.environ.setdefault("BSCCM_WORK", str(WORK))
    p85 = sorted((ROOT / ".agent-research/results").glob("N085-*/n085_score.py"))[0]
    src = p85.read_text()
    src = src[: src.index("SETS = {")]
    ns = {}
    exec(compile(src, str(p85), "exec"), ns)
    L0, members, comp = ns["L"], ns["members"], ns["comp"]

    def Lsw(r, d):
        if d == "b01":
            cand = WORK / "runs" / f"n130_{r}_wcls0_b01" / "eval_preds.npz"
            if cand.exists():
                return np.load(cand)
        return L0(r, d)

    ns["L"] = Lsw
    e14_preds = {}
    for d in ("b10", "b01"):
        m, G_e = members(d)
        mem = dict(m)
        for pre in ("n103_cnxb", "n110_cnxl", "n110_cnxb4"):
            mem[pre + "_plain"] = np.mean([Lsw(f"{pre}_plain_s{s}", d)["P"] for s in (0, 1)], 0)
            mem[pre + "_comp"] = comp(f"{pre}_tpfov_s0", f"{pre}_panel_s0", d)[0]
        e14_preds[d] = (G_e, np.mean(list(mem.values()), axis=0))

    ctrl_preds = {d: load_ensemble([f"n134_ctrl_b400_s2_{d}"]) for d in ("b10", "b01")}

    arms = {
        "E12 cross-draw": e12_preds,
        "N106 both-draw s0": n106_s0,
        "N106 both-draw 2s": n106_2s,
        "E14-wcls0 cross-draw": e14_preds,
        "Ctrl B400 s2": ctrl_preds,
    }

    cm_rows, rec_rows = [], []
    results = {}
    for arm_name, p_dict in arms.items():
        res = compute_helma_cm(p_dict, Y, M, names)
        results[arm_name] = res
        lin_names = [x[0] for x in LINEAGES]
        for split_tag, c_mat, n_vec, rec_vec in (
            ("summed", res["counts_total"], res["n_total"], res["recall_total"]),
            ("b10", res["dirs"]["b10"]["counts"], res["dirs"]["b10"]["n"], res["dirs"]["b10"]["recall"]),
            ("b01", res["dirs"]["b01"]["counts"], res["dirs"]["b01"]["n"], res["dirs"]["b01"]["recall"]),
        ):
            pct = 100.0 * c_mat / np.maximum(n_vec[:, None], 1)
            for i, lt in enumerate(lin_names):
                for j, lp in enumerate(lin_names):
                    cm_rows.append(dict(
                        arm=arm_name, split=split_tag, truth=lt, predicted=lp,
                        count=int(c_mat[i, j]), n_row=int(n_vec[i]), row_pct=float(pct[i, j]),
                    ))
        for i, lt in enumerate(lin_names):
            rec_rows.append(dict(
                arm=arm_name, lineage=lt,
                n_b10=int(res["dirs"]["b10"]["n"][i]), n_b01=int(res["dirs"]["b01"]["n"][i]),
                n_sum=int(res["n_total"][i]),
                recall_b10=float(res["dirs"]["b10"]["recall"][i]),
                recall_b01=float(res["dirs"]["b01"]["recall"][i]),
                recall_sum=float(res["recall_total"][i]),
            ))
        rec_rows.append(dict(
            arm=arm_name, lineage="MEAN_6",
            n_b10=int(res["dirs"]["b10"]["n"].sum()), n_b01=int(res["dirs"]["b01"]["n"].sum()),
            n_sum=int(res["n_total"].sum()),
            recall_b10=float(res["dirs"]["b10"]["mean_recall"]),
            recall_b01=float(res["dirs"]["b01"]["mean_recall"]),
            recall_sum=float(res["mean_recall_total"]),
        ))

    pd.DataFrame(cm_rows).to_csv(RES / "BSCCM_n145_initial_confusion.csv", index=False)
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(RES / "BSCCM_n145_initial_recalls.csv", index=False)
    print(df_rec[df_rec["arm"].isin(["E12 cross-draw", "N106 both-draw s0", "E14-wcls0 cross-draw"])].round(4).to_string(index=False))

    # Build Figure (3 panels: a E12 CM, b N106 s0 CM, c b10 vs b01 per-lineage recall)
    e12_r = results["E12 cross-draw"]
    n106_r = results["N106 both-draw s0"]
    short_labels = [x[0] for x in LINEAGES]
    full_labels = [x[2] for x in LINEAGES]

    pal = pfig.colors(
        ["12-model cross-draw (Test Draw 0)", "12-model cross-draw (Test Draw 1)", "Both-draw oracle (Test Draw 0)", "Both-draw oracle (Test Draw 1)"],
        baseline=["12-model cross-draw (Test Draw 0)"],
        primary="12-model cross-draw (Test Draw 1)",
        root=ROOT,
        persist=False,
    )
    c_e12_b10, c_e12_b01, c_n106_b10, c_n106_b01 = pal[0], pal[1], pal[2], pal[3]

    def build():
        fig, placeholder = pfig.figure(height_mm=142, slide_mm="full")
        placeholder.remove()
        grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1.0), width_ratios=(1.0, 1.0))
        ax0 = fig.add_subplot(grid[0, 0])
        ax1 = fig.add_subplot(grid[0, 1])
        ax2 = fig.add_subplot(grid[1, :])

        pfig.heatmap(ax0, e12_r["pct_total"], short_labels, short_labels, vmin=0, vmax=100, label="Row %", values="{:.1f}")
        ax0.set(xlabel="Predicted lineage (12-model cross-draw)", ylabel="True gated lineage", aspect="equal")
        for tk in ax0.get_xticklabels():
            tk.set(rotation=25, ha="right", rotation_mode="anchor")

        pfig.heatmap(ax1, n106_r["pct_total"], short_labels, short_labels, vmin=0, vmax=100, label="Row %", values="{:.1f}")
        ax1.set(xlabel="Predicted lineage (Both-draw oracle, 1 seed)", ylabel="", aspect="equal")
        for tk in ax1.get_xticklabels():
            tk.set(rotation=25, ha="right", rotation_mode="anchor")

        x = np.arange(len(LINEAGES))
        w = 0.19
        ax2.bar(x - 1.5 * w, e12_r["dirs"]["b10"]["recall"] * 100.0, width=w, color=c_e12_b10, edgecolor="black", linewidth=0.5 * pfig.K, label="12-model cross-draw (Test Draw 0)")
        ax2.bar(x - 0.5 * w, e12_r["dirs"]["b01"]["recall"] * 100.0, width=w, color=c_e12_b01, edgecolor="black", linewidth=0.5 * pfig.K, label="12-model cross-draw (Test Draw 1)")
        ax2.bar(x + 0.5 * w, n106_r["dirs"]["b10"]["recall"] * 100.0, width=w, color=c_n106_b10, edgecolor="black", linewidth=0.5 * pfig.K, label="Both-draw oracle (Test Draw 0)")
        ax2.bar(x + 1.5 * w, n106_r["dirs"]["b01"]["recall"] * 100.0, width=w, color=c_n106_b01, edgecolor="black", linewidth=0.5 * pfig.K, label="Both-draw oracle (Test Draw 1)")
        ax2.axhline(100.0 / 6.0, linestyle="--", linewidth=0.9 * pfig.K, color="#555555", label="Chance (16.7%)")
        ax2.set(ylabel="Lineage recall (%)", ylim=(0, 108), xticks=x, xlim=(-0.55, len(LINEAGES) - 0.45))
        ax2.set_xticklabels(full_labels)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)
        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N145_initial_confusion"),
        venue="nature",
        fig_no="S1",
        source=[
            str((RES / "BSCCM_n145_initial_confusion.csv").relative_to(ROOT)),
            str((RES / "BSCCM_n145_initial_recalls.csv").relative_to(ROOT)),
        ],
        title="Cross-draw and both-draw six-lineage confusion matrices exhibit a Draw-1 T-cell recall drop.",
        claim=(
            f"Using z-scored argmax across six single-marker outputs on split-2 test cells, the 12-model cross-draw ensemble averages "
            f"{e12_r['mean_recall_total']*100:.1f}% lineage recall (summed diagonal) and the single-seed both-draw oracle averages "
            f"{n106_r['mean_recall_total']*100:.1f}%, with Test Draw 1 T-cell recall falling to {e12_r['dirs']['b01']['recall'][0]*100:.1f}% "
            f"in cross-draw and {n106_r['dirs']['b01']['recall'][0]*100:.1f}% in the both-draw oracle."
        ),
        method=(
            "Per test draw (split 2), each of the six predicted lineage outputs (CD3, CD19, CD56, CD14, CD16, CD123) "
            "is z-scored across all split-2 evaluation cells of that draw, and predicted lineage is argmax over the six "
            "z-scores without fitting a classifier. True lineage positives on each single-stain slide are gated by the "
            "density minimum of a 2-component GaussianMixture (random_state=0), raised to median + 3 * 1.4826 * MAD for "
            "all markers except CD16. Raw count matrices are summed across Test Draw 0 (train Draw 1) and Test Draw 1 "
            "(train Draw 0) and row-normalised to 100%."
        ),
        params={
            "12-model cross-draw recall": f"mean {e12_r['mean_recall_total']*100:.1f}% (T {e12_r['recall_total'][0]*100:.1f}%, B {e12_r['recall_total'][1]*100:.1f}%, NK {e12_r['recall_total'][2]*100:.1f}%, Mono {e12_r['recall_total'][3]*100:.1f}%, Neutro {e12_r['recall_total'][4]*100:.1f}%, Baso/pDC {e12_r['recall_total'][5]*100:.1f}%)",
            "Both-draw oracle recall": f"mean {n106_r['mean_recall_total']*100:.1f}% (T {n106_r['recall_total'][0]*100:.1f}%, B {n106_r['recall_total'][1]*100:.1f}%, NK {n106_r['recall_total'][2]*100:.1f}%, Mono {n106_r['recall_total'][3]*100:.1f}%, Neutro {n106_r['recall_total'][4]*100:.1f}%, Baso/pDC {n106_r['recall_total'][5]*100:.1f}%)",
            "row counts Test Draw 0": f"T={int(e12_r['dirs']['b10']['n'][0])}, B={int(e12_r['dirs']['b10']['n'][1])}, NK={int(e12_r['dirs']['b10']['n'][2])}, Mono={int(e12_r['dirs']['b10']['n'][3])}, Neutro={int(e12_r['dirs']['b10']['n'][4])}, Baso/pDC={int(e12_r['dirs']['b10']['n'][5])}",
            "row counts Test Draw 1": f"T={int(e12_r['dirs']['b01']['n'][0])}, B={int(e12_r['dirs']['b01']['n'][1])}, NK={int(e12_r['dirs']['b01']['n'][2])}, Mono={int(e12_r['dirs']['b01']['n'][3])}, Neutro={int(e12_r['dirs']['b01']['n'][4])}, Baso/pDC={int(e12_r['dirs']['b01']['n'][5])}",
            "Test Draw 1 T recall": f"Cross-draw {e12_r['dirs']['b01']['recall'][0]*100:.1f}%, Both-draw oracle {n106_r['dirs']['b01']['recall'][0]*100:.1f}%",
        },
        panels={
            "a": {
                "legend": "12-model cross-draw ensemble row-normalised 6-lineage confusion matrix (summed across both test draws).",
                "why": "Aggregating both directions establishes the baseline cross-draw lineage confusion pattern before pairing perturbations.",
            },
            "b": {
                "legend": "Both-draw oracle (1 seed) row-normalised 6-lineage confusion matrix.",
                "why": "Comparing the both-draw oracle against cross-draw shows that training on both draws leaves the same summed 64% recall bottleneck.",
            },
            "c": {
                "legend": "Per-direction lineage recall percentages for the 12-model cross-draw ensemble and both-draw oracle on Test Draw 0 and Test Draw 1.",
                "why": "Splitting directions reveals that Test Draw 1 T-cell recall drops to 43-46% even in the both-draw oracle model.",
            },
        },
        arrangement="Panel a shows 12-model cross-draw confusion, panel b shows both-draw oracle confusion, and panel c resolves draw-specific recall per lineage.",
    )
    print("DELIVERED:", OUT / "BSCCM_N145_initial_confusion", flush=True)


if __name__ == "__main__":
    main()
