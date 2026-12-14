"""Origin: cc (Claude Code, 2026-12-13) - Clean summary figure for 6-lineage classification progress.
Purpose: Deliver BSCCM_lineage_progress_summary to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Cross-draw 6-lineage balanced accuracy (without target-draw calibration) and 6-lineage macro
    PR-AUC across key model architectures and training recipes.
  - Panel b: Per-lineage recall (%) comparing the 14-model baseline against Logit-adjusted multi-label
    training across all six white blood cell lineages.
  - Panel c: Signed per-lineage recall shift (Logit-adjusted multi-label minus 14-model baseline, percentage points).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
SC143 = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_scores.csv"
SC148 = ROOT / ".agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_scores.csv"
SC149 = ROOT / ".agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_bsccm_scores.csv"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    sc143 = pd.read_csv(SC143).set_index("arm")
    sc149 = pd.read_csv(SC149).set_index("arm")
    sc = pd.read_csv(SC148).set_index("arm")
    sc = pd.concat([sc, sc143.loc[["n143_ens3 [lin]"]], sc149.loc[["N149-S2-Blend [lin]", "N149-S2 + N148 [lin]"]]])

    models = [
        ("E14-wcls0", "14-model baseline"),
        ("Plain-5", "5-model plain"),
        ("n137a_ens3", "Reg. ConvNeXt-B"),
        ("n142a_ens3 [lin]", "Logit-adj. multi-label"),
        ("n144_ens3 [lin]", "Dual-zoom + ResMLP"),
        ("n143_ens3 [lin]", "OOF distillation"),
        ("N148-ConvNeXt3 [lin]", "3-ConvNeXt MLP"),
        ("Calib-All (N142+N144+N148) [lin]", "Calib. combined"),
        ("N149-S2-Blend [lin]", "5-DS -> BSCCM adapted"),
        ("N149-S2 + N148 [lin]", "5-DS + BSCCM ens."),
    ]
    arm_keys = [k for k, _ in models]
    arm_lbls = [lbl for _, lbl in models]
    bal_vals = np.array([float(sc.loc[k, "bal_raw"]) for k in arm_keys], dtype=float)
    pr_vals = np.array([float(sc.loc[k, "macro_prauc"]) for k in arm_keys], dtype=float)

    lineages = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    rec_cols = [f"rec_raw_{lin}" for lin in lineages]
    rec_base = 100.0 * sc.loc["E14-wcls0", rec_cols].to_numpy(dtype=float)
    rec_best = 100.0 * sc.loc["n142a_ens3 [lin]", rec_cols].to_numpy(dtype=float)
    deltas_pp = rec_best - rec_base

    pal = pfig.colors(
        ["14-model baseline", "Logit-adj. multi-label", "Macro PR-AUC (6 lin.)"],
        baseline=["14-model baseline"],
        primary="Logit-adj. multi-label",
        root=ROOT,
        persist=False,
    )
    c_base, c_best, c_pr = pal[0], pal[1], pal[2]
    cmap_div = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=86, slide_mm="full", width_ratios=(1.15, 1.1, 0.85))

        x0 = np.arange(len(models))
        w = 0.36
        ax0.bar(x0 - w / 2, bal_vals, width=w, color=c_best, edgecolor="black", linewidth=0.55 * pfig.K, label="6-lin. bal. acc.")
        ax0.bar(x0 + w / 2, pr_vals, width=w, color=c_pr, edgecolor="black", linewidth=0.55 * pfig.K, label="Macro PR-AUC")
        ax0.set(ylabel="Unseen-draw score", ylim=(0.60, 0.715), xticks=x0)
        ax0.set_xticklabels(arm_lbls, rotation=26, ha="right")
        ax0.legend(loc="upper right", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        x1 = np.arange(len(lineages))
        w1 = 0.36
        ax1.bar(x1 - w1 / 2, rec_base, width=w1, color=c_base, edgecolor="black", linewidth=0.55 * pfig.K, label="14-model baseline")
        ax1.bar(x1 + w1 / 2, rec_best, width=w1, color=c_best, edgecolor="black", linewidth=0.55 * pfig.K, label="Logit-adj. multi-label")
        ax1.axhline(100.0 / 6.0, ls="--", lw=0.85 * pfig.K, color="#555555", label="Chance (16.7%)")
        ax1.set(ylabel="Per-lineage recall (%)", ylim=(0.0, 108.0), xticks=x1)
        ax1.set_xticklabels(lineages, rotation=22, ha="right")
        ax1.legend(loc="upper right", frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        y2 = np.arange(len(lineages))
        bcols = [cmap_div(0.82) if d >= 0 else cmap_div(0.18) for d in deltas_pp]
        ax2.barh(y2, deltas_pp, color=bcols, edgecolor="black", linewidth=0.55 * pfig.K, height=0.60)
        ax2.axvline(0.0, color="black", linewidth=0.8)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(lineages)
        ax2.invert_yaxis()
        ax2.set(xlabel="Recall shift (pp vs baseline)", xlim=(-4.5, 12.0))
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_lineage_progress_summary"),
        venue="nature",
        fig_no="13",
        source=[str(SC143.relative_to(ROOT)), str(SC148.relative_to(ROOT)), str(SC149.relative_to(ROOT))],
        title="Calibrated multi-label and multi-backbone residual MLP models raise unseen-draw six-lineage balanced accuracy to 67.5% and macro PR-AUC to 0.695.",
        claim=(
            "Evaluated without target-draw calibration on unseen blood-draw slides, the logit-adjusted multi-label ensemble "
            "raises six-lineage balanced accuracy from 65.1% (14-model baseline) and 64.3% (Regularized ConvNeXt-B) to "
            "67.5% (B-cell recall +10.1 pp, Baso/pDC +4.0 pp, NK +3.6 pp), while extending residual MLP heads across "
            "ConvNeXt-Large/Base/Small lifts macro PR-AUC to 0.6931 (and 0.6947 when combined across calibrated ensembles)."
        ),
        method=(
            "Ensembles are evaluated on held-out split-2 cells averaged across both blood-draw transfer directions "
            "(train on Draw 1 -> test on Draw 0, and train on Draw 0 -> test on Draw 1). Ground-truth lineage positives on "
            "each single-antibody slide follow uncensored two-component GMM valley gating (excluding floor-clamped negative "
            "spikes). Predictions take uncalibrated argmax over six lineage outputs without target-batch Z-scoring."
        ),
        params={
            "6-lineage balanced accuracy": "14-model baseline 65.1%, 5-model plain 66.4%, Reg. ConvNeXt-B 64.3%, Logit-adj. multi-label 67.5%, 3-ConvNeXt MLP 67.0%, Calib. combined 65.5%, 5-DS -> BSCCM adapted 65.1%, 5-DS + BSCCM ens. 65.6%",
            "Macro PR-AUC (6 lineages)": "Calib. combined 0.695, 3-ConvNeXt MLP 0.693, 5-DS + BSCCM ens. 0.690, 5-model plain 0.685, Dual-zoom+ResMLP 0.683, 14-model baseline 0.681",
            "Per-lineage recall shift (pp)": f"T {deltas_pp[0]:+.1f}, B {deltas_pp[1]:+.1f}, NK {deltas_pp[2]:+.1f}, Mono {deltas_pp[3]:+.1f}, Neutro {deltas_pp[4]:+.1f}, Baso/pDC {deltas_pp[5]:+.1f}",
        },
        panels={
            "a": {
                "legend": "Cross-draw six-lineage balanced accuracy (blue) and six-lineage macro PR-AUC (teal) across six model families without target-draw calibration.",
                "why": "Summarizes threshold-dependent balanced recall and threshold-free precision-recall progression side by side.",
            },
            "b": {
                "legend": "Per-lineage recall (%) comparing the 14-model continuous regression baseline (grey) against the Logit-adjusted multi-label lineage head (blue) across all six WBC lineages.",
                "why": "Pinpoints how absolute recall differs between abundant and rare leukocyte lineages.",
            },
            "c": {
                "legend": "Signed per-lineage recall difference (Logit-adjusted multi-label minus 14-model baseline, in percentage points; blue positive, red negative).",
                "why": "Makes rare-lineage gains (+10.1 pp B, +4.0 pp Baso/pDC, +3.6 pp NK) immediately clear alongside minimal shifts on abundant Neutro/T/Mono.",
            },
        },
        arrangement="Panel a compares overall model performance, panel b compares absolute per-lineage recall, and panel c isolates the signed percentage-point gains.",
    )
    print("DELIVERED:", OUT / "BSCCM_lineage_progress_summary")


if __name__ == "__main__":
    main()
