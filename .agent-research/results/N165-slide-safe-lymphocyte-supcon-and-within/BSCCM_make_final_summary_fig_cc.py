"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_final_lymphocyte_alignment_summary Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n165_n166_scores.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")

    # Panel a: 4 summary metrics on Clean FOV Gates across 4 progression arms
    arm_a = [
        ("Plain-5", "Original Baseline"),
        ("CrossFam-Clean50 [src-reg+lin]", "Prior Cross-Family"),
        ("N159+N165 (Conv2) [lin]", "Contrastive ConvNeXt"),
        ("CrossFam-Final-All + Cleanet HLADR", "Final 4-Arch. + Prior"),
    ]
    met_a = [
        ("clean_bal", "6-Lin. Bal. Acc."),
        ("clean_bal3", "T/B/NK 3-Way"),
        ("clean_macro_f1", "Macro F1"),
        ("clean_macro_prauc", "Macro PR-AUC"),
    ]
    vals_a = {lbl: [float(sc.loc[k, col]) for col, _ in met_a] for k, lbl in arm_a}

    # Panel b: Per-lineage recall across all 6 lineages (Global vs Clean FOV)
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    arm_b = [
        ("CrossFam-Clean50 [src-reg+lin]", "rec_", "Prior Cross-Family (Global)"),
        ("CrossFam-Final-All + Cleanet HLADR", "rec_", "Final 4-Arch. + Prior (Global)"),
        ("N159+N165 (Conv2) [lin]", "clean_rec_", "Contrastive ConvNeXt (Clean)"),
        ("CrossFam-Final-All + Cleanet HLADR", "clean_rec_", "Final 4-Arch. + Prior (Clean)"),
    ]
    vals_b = {lbl: [100.0 * float(sc.loc[k, f"{pre}{ln}"]) for ln in lins] for k, pre, lbl in arm_b}

    # Panel c: Cross-draw Pearson r across all 8 single surface markers
    mk_cols = ["CD19", "HLADR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mk_lbls = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    arm_c = [
        ("Plain-5", "Original Baseline"),
        ("N159+N165 (Conv2) [lin]", "Contrastive ConvNeXt"),
        ("CrossFam-Final-All + Cleanet HLADR", "Final 4-Arch. + Prior"),
    ]
    vals_c = {lbl: [float(sc.loc[k, c]) for c in mk_cols] for k, lbl in arm_c}

    pal_a = pfig.colors(
        [lbl for _, lbl in arm_a],
        baseline=["Original Baseline"],
        primary="Final 4-Arch. + Prior",
        root=ROOT,
        persist=False,
    )
    pal_b = pfig.colors(
        [lbl for _, _, lbl in arm_b],
        baseline=["Prior Cross-Family (Global)"],
        primary="Final 4-Arch. + Prior (Clean)",
        root=ROOT,
        persist=False,
    )
    pal_c = pfig.colors(
        [lbl for _, lbl in arm_c],
        baseline=["Original Baseline"],
        primary="Final 4-Arch. + Prior",
        root=ROOT,
        persist=False,
    )

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=100, slide_mm="full", width_ratios=(1.12, 1.18, 1.25))

        x0 = np.arange(len(met_a))
        w0 = 0.19
        for idx, (_, lbl) in enumerate(arm_a):
            off = (idx - 1.5) * w0
            ax0.bar(x0 + off, vals_a[lbl], width=w0, color=pal_a[idx], edgecolor="black", linewidth=0.4 * pfig.K, label=lbl)
        ax0.set(ylabel="Clean-FOV score", ylim=(0.60, 0.86), xticks=x0)
        ax0.set_xticklabels([ml for _, ml in met_a], rotation=24, ha="right")
        ax0.legend(loc="upper left", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        x1 = np.arange(len(lins))
        w1 = 0.19
        for idx, (_, _, lbl) in enumerate(arm_b):
            off = (idx - 1.5) * w1
            ax1.bar(x1 + off, vals_b[lbl], width=w1, color=pal_b[idx], edgecolor="black", linewidth=0.4 * pfig.K, label=lbl)
        ax1.set(ylabel="Lineage recall (%)", ylim=(32.0, 108.0), xticks=x1)
        ax1.set_xticklabels(lins, rotation=24, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        x2 = np.arange(len(mk_lbls))
        w2 = 0.25
        for idx, (_, lbl) in enumerate(arm_c):
            off = (idx - 1.0) * w2
            ax2.bar(x2 + off, vals_c[lbl], width=w2, color=pal_c[idx], edgecolor="black", linewidth=0.4 * pfig.K, label=lbl)
        ax2.set(ylabel="Cross-draw Pearson r", ylim=(0.35, 0.98), xticks=x2)
        ax2.set_xticklabels(mk_lbls, rotation=26, ha="right")
        ax2.legend(loc="upper left", frameon=False, ncol=1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    orig_b = float(sc.loc["Plain-5", "clean_bal"]) * 100.0
    fin_b = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "clean_bal"]) * 100.0
    fin_f1 = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "clean_macro_f1"]) * 100.0
    fin_pr = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "clean_macro_prauc"])
    con_nk = float(sc.loc["N159+N165 (Conv2) [lin]", "clean_rec_NK"]) * 100.0
    pri_nk = float(sc.loc["CrossFam-Clean50 [src-reg+lin]", "rec_NK"]) * 100.0
    con_cd19 = float(sc.loc["N159+N165 (Conv2) [lin]", "CD19"])
    orig_cd19 = float(sc.loc["Plain-5", "CD19"])
    fin_m8 = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "mean8"])
    fin_hladr = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "HLADR"])
    fin_goal = float(sc.loc["CrossFam-Final-All + Cleanet HLADR", "GOAL"])

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_final_lymphocyte_alignment_summary"),
        venue="nature",
        fig_no="29",
        source=[str(SC_CSV.relative_to(ROOT))],
        title="Multi-corpus contrastive lymphocyte supervision and four-architecture cross-family integration advance both six-lineage classification and eight-marker label-free alignment.",
        claim=(
            f"Relative to the original five-seed regression baseline ({orig_b:.1f}% clean six-lineage balanced accuracy, CD19 r={orig_cd19:.3f}), "
            f"the Final Four-Architecture Super-Ensemble with external Cleanet HLA-DR prior raises clean-FOV six-lineage balanced accuracy to "
            f"{fin_b:.1f}% (macro F1 {fin_f1:.1f}%, macro PR-AUC {fin_pr:.3f}), lifts global balanced accuracy to {float(sc.loc['CrossFam-Final-All + Cleanet HLADR', 'bal'])*100:.1f}%, "
            f"and improves mean eight-marker correlation to {fin_m8:.4f} (11-target mean r {fin_goal:.4f}, HLA-DR {fin_hladr:.4f}). "
            f"Meanwhile, the Contrastive ConvNeXt ensemble lifts worst-marker CD19 correlation to {con_cd19:.4f} and drives clean NK recall "
            f"from {pri_nk:.1f}% in the prior global cross-family baseline to {con_nk:.1f}%."
        ),
        method=(
            "Strictly inductive cross-draw BSCCM evaluation combining ConvNeXt-Base, ConvNeXt-Large, SuperBloom-Large, and DinoBloom-Large "
            "models trained across five WBC and lymphocyte datasets (BSCCM, S-BIAD452, Cleanet A8, LymphoMNIST, and BBBC045). "
            "All gate thresholds, source-draw normalization constants, and HLA-DR co-expression prior weights are computed strictly without target-draw leakage."
        ),
        params={
            "Original Baseline (Clean FOV)": f"bal. acc.={orig_b:.1f}%, T/B/NK={float(sc.loc['Plain-5', 'clean_bal3'])*100:.1f}%, CD19 r={orig_cd19:.4f}, mean8={float(sc.loc['Plain-5', 'mean8']):.4f}",
            "Contrastive ConvNeXt": f"clean bal.={float(sc.loc['N159+N165 (Conv2) [lin]', 'clean_bal'])*100:.1f}%, clean NK={con_nk:.1f}%, worst-marker CD19 r={con_cd19:.4f}, PR-AUC={float(sc.loc['N159+N165 (Conv2) [lin]', 'clean_macro_prauc']):.3f}",
            "Final 4-Arch. + Prior": f"clean bal.={fin_b:.1f}%, global bal.={float(sc.loc['CrossFam-Final-All + Cleanet HLADR', 'bal'])*100:.1f}%, F1={fin_f1:.1f}%, PR-AUC={fin_pr:.3f}, mean8={fin_m8:.4f}, HLA-DR={fin_hladr:.4f}",
        },
        panels={
            "a": {
                "legend": "Clean-FOV six-lineage balanced accuracy, three-way T/B/NK accuracy, macro F1, and macro PR-AUC across the Original Baseline, Prior Cross-Family ensemble, Contrastive ConvNeXt ensemble, and Final Four-Architecture Super-Ensemble with HLA-DR prior.",
                "why": "Summarizes steady, orthogonal gains across all aggregate classification and ranking quality metrics.",
            },
            "b": {
                "legend": "Per-lineage recall (%) across all six blood cell lineages comparing prior global gates, final global gates, contrastive ConvNeXt clean-FOV gates, and final four-architecture clean-FOV gates.",
                "why": "Shows where contrastive learning rescues NK recall while FOV gating eliminates mislabeled sparse B-cell and neutrophil confounds.",
            },
            "c": {
                "legend": "Cross-draw Pearson r across eight single surface markers comparing Original Baseline, Contrastive ConvNeXt, and Final Four-Architecture Super-Ensemble with HLA-DR prior.",
                "why": "Confirms that gains in difficult sparse markers (CD19, HLA-DR, CD123) preserve top performance across abundant myeloid and T-cell markers.",
            },
        },
        arrangement="Panel a compares aggregate classification metrics, panel b resolves recall per lineage under global and clean FOV gates, and panel c reports cross-draw Pearson r across all eight surface markers.",
    )
    print("DELIVERED:", OUT / "BSCCM_final_lymphocyte_alignment_summary")


if __name__ == "__main__":
    main()
