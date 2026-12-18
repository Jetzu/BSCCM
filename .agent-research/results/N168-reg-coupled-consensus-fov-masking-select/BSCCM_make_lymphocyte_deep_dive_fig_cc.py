"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_lymphocyte_tbnk_deep_dive Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N168-reg-coupled-consensus-fov-masking-select"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n168_n170_scores.csv"
LIN_CSV = RES / "BSCCM_n168_n170_per_lineage.csv"
CM_CSV = RES / "BSCCM_n168_n170_confusion.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    lin = pd.read_csv(LIN_CSV)
    cm = pd.read_csv(CM_CSV)

    # Panel a: Clean-FOV pairwise T vs B, T vs NK, B vs NK AUROC across 5 model families/upgrades
    arms_a = [
        ("E14-wcls0 [reg]", "Baseline Reg."),
        ("n161_s2_sbl_ens2 [lin]", "SuperBloom-L"),
        ("n163_s2_dbl_ens2 [lin]", "DinoBloom-L"),
        ("n168_s2_cnxb_ens2 [lin]", "FOV-Coupled CNN"),
        ("N168+N169 + ViT-All4 [lin]", "Cross-Family Ens."),
    ]
    pair_cols = [("clean_pair_T_B", "T vs. B"), ("clean_pair_T_NK", "T vs. NK"), ("clean_pair_B_NK", "B vs. NK")]
    a_vals = {lbl: [float(sc.loc[k, col]) for col, _ in pair_cols] for k, lbl in arms_a}

    # Panel b: Clean-FOV Average Precision across all 6 lineages
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    arms_b = [
        ("E14-wcls0 [reg]", "Baseline Reg."),
        ("n168_s2_cnxb_ens2 [lin]", "FOV-Coupled CNN"),
        ("N168+N169 + ViT-All4 [lin]", "Cross-Family Ens."),
    ]
    b_vals = {
        lbl: [float(lin[(lin["arm"] == k) & (lin["lineage"] == ln)]["ap_clean"].iloc[0]) for ln in lins]
        for k, lbl in arms_b
    }

    # Panel c: Restricted 3x3 Within-Lymphocyte Clean-FOV Confusion Matrix (T, B, NK re-normalized to 100%)
    lym = ["T", "B", "NK"]
    new_arm = "N168+N169 + ViT-All4 [lin]"
    sub3 = cm[(cm["arm"] == new_arm) & (cm["gate"] == "clean_fov") & (cm["true"].isin(lym)) & (cm["pred"].isin(lym))]
    m3 = sub3.pivot(index="true", columns="pred", values="recall").loc[lym, lym].to_numpy(dtype=float)
    m3_norm = 100.0 * m3 / np.maximum(m3.sum(axis=1, keepdims=True), 1e-12)

    pal_a = pfig.colors([l for _, l in arms_a], baseline=["Baseline Reg."], primary="Cross-Family Ens.", root=ROOT, persist=False)
    pal_b = pfig.colors([l for _, l in arms_b], baseline=["Baseline Reg."], primary="Cross-Family Ens.", root=ROOT, persist=False)
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=96, slide_mm="full", width_ratios=(1.08, 1.15, 0.90))
        k = pfig.K

        # Panel a
        x0 = np.arange(len(pair_cols))
        w0 = 0.16
        for idx, (_, lbl) in enumerate(arms_a):
            off = (idx - 2.0) * w0
            ax0.bar(x0 + off, a_vals[lbl], width=w0, color=pal_a[idx], edgecolor="black", linewidth=0.4 * k, label=lbl)
        ax0.set(ylabel="Pairwise lymphocyte AUROC", ylim=(0.74, 1.07), xticks=x0)
        ax0.set_xticklabels([pl for _, pl in pair_cols])
        ax0.legend(loc="upper left", frameon=False, ncol=2)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        x1 = np.arange(len(lins))
        w1 = 0.25
        for idx, (_, lbl) in enumerate(arms_b):
            off = (idx - 1.0) * w1
            ax1.bar(x1 + off, b_vals[lbl], width=w1, color=pal_b[idx], edgecolor="black", linewidth=0.45 * k, label=lbl)
        ax1.set(ylabel="Clean-FOV precision-recall AP", ylim=(0.35, 1.18), xticks=x1)
        ax1.set_xticklabels(lins, rotation=26, ha="right")
        ax1.legend(loc="upper left", frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        pfig.heatmap(
            ax2,
            m3_norm,
            lym,
            lym,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=100.0,
            label="Within-lymph. %",
            values="{:.1f}",
        )
        ax2.set(
            xlabel=f"Predicted subset ({100.0 * float(sc.loc[new_arm, 'clean_bal3']):.1f}% 3-way)",
            ylabel="True clean-FOV lymphocyte",
        )

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_lymphocyte_tbnk_deep_dive"),
        venue="nature",
        fig_no="33",
        source=[str(SC_CSV.relative_to(ROOT)), str(LIN_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Lymphocyte subset discrimination across T, B, and NK cells reaches high pairwise AUROC and 73.6% three-way balanced accuracy.",
        claim=(
            f"Pairwise clean-FOV lymphocyte AUROC advances from {a_vals['Baseline Reg.'][0]:.3f} (T vs B), {a_vals['Baseline Reg.'][1]:.3f} (T vs NK), "
            f"and {a_vals['Baseline Reg.'][2]:.3f} (B vs NK) in the baseline regression model to {a_vals['Cross-Family Ens.'][0]:.3f}, "
            f"{a_vals['Cross-Family Ens.'][1]:.3f}, and {a_vals['Cross-Family Ens.'][2]:.3f} in the newest Cross-Family Ensemble "
            f"(3-way T/B/NK balanced accuracy {100.0 * float(sc.loc[new_arm, 'clean_bal3']):.1f}%). "
            f"Per-lineage clean-FOV average precision jumps from {b_vals['Baseline Reg.'][1]:.3f} to {b_vals['Cross-Family Ens.'][1]:.3f} for B cells "
            f"and {b_vals['Baseline Reg.'][2]:.3f} to {b_vals['Cross-Family Ens.'][2]:.3f} for NK cells, leaving within-lymphocyte T vs NK overlap "
            f"({m3_norm[2,0]:.1f}% NK->T and {m3_norm[0,2]:.1f}% T->NK) as the dominant remaining error mode."
        ),
        method=(
            "Cross-draw evaluation on held-out BSCCM blood draws using clean-FOV consensus gates without target-draw leakage. "
            "Pairwise lymphocyte AUROC ranks one-versus-one score margins between gated subsets; Average Precision evaluates precision-recall area "
            "within each lineage slide; panel c row-normalizes clean-FOV predictions restricted to the T, B, and NK classes."
        ),
        params={
            "Baseline Pairwise AUROC": f"T vs B={a_vals['Baseline Reg.'][0]:.3f}, T vs NK={a_vals['Baseline Reg.'][1]:.3f}, B vs NK={a_vals['Baseline Reg.'][2]:.3f}",
            "Newest Pairwise AUROC": f"T vs B={a_vals['Cross-Family Ens.'][0]:.3f}, T vs NK={a_vals['Cross-Family Ens.'][1]:.3f}, B vs NK={a_vals['Cross-Family Ens.'][2]:.3f}",
            "Average Precision Gains": f"B {b_vals['Baseline Reg.'][1]:.3f}->{b_vals['Cross-Family Ens.'][1]:.3f}, NK {b_vals['Baseline Reg.'][2]:.3f}->{b_vals['Cross-Family Ens.'][2]:.3f}, Baso/pDC {b_vals['Baseline Reg.'][5]:.3f}->{b_vals['Cross-Family Ens.'][5]:.3f}",
        },
        panels={
            "a": {
                "legend": "Pairwise clean-FOV AUROC separating T vs B, T vs NK, and B vs NK cells across five model families and objective upgrades.",
                "why": "Demonstrates monotonic gain across all three lymphocyte boundaries from contrastive and FOV-coupled training.",
            },
            "b": {
                "legend": "Clean-FOV precision-recall Average Precision across all six WBC lineages comparing baseline regression, FOV-coupled CNN, and cross-family ensemble.",
                "why": "Highlights dramatic ranking improvements on rare B, NK, and Baso/pDC subsets where accuracy alone saturates.",
            },
            "c": {
                "legend": "Three-way within-lymphocyte clean-FOV confusion matrix (%) showing residual T vs NK overlap while B cells separate cleanly.",
                "why": "Pinpoints cytotoxic T vs NK morphological similarity as the primary biological boundary limiting 3-way recall.",
            },
        },
        arrangement="Three-panel lymphocyte analysis progressing from pairwise lymphocyte AUROCs (a) and six-lineage precision-recall area (b) to the three-way within-lymphocyte confusion matrix (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_lymphocyte_tbnk_deep_dive")


if __name__ == "__main__":
    main()
