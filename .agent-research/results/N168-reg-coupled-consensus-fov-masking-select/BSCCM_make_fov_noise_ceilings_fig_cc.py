"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_fov_noise_and_label_ceilings Nature figure (zero internal IDs)."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES_NEW = ROOT / ".agent-research/results/N168-reg-coupled-consensus-fov-masking-select"
RES_D1 = Path(glob.glob(str(ROOT / ".agent-research/results/N167-*"))[0])
RES_CEIL = Path(glob.glob(str(ROOT / ".agent-research/results/N126-*"))[0])
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

D1_CSV = RES_D1 / "BSCCM_n167_d1_fov_var.csv"
CEIL_CSV = RES_CEIL / "BSCCM_per_marker_ceiling_cc.csv"
WF_CSV = RES_NEW / "BSCCM_n168_n170_within_fov.csv"
CM_CSV = RES_NEW / "BSCCM_n168_n170_confusion.csv"


def main():
    d1 = pd.read_csv(D1_CSV)
    ceil = pd.read_csv(CEIL_CSV).set_index("target")
    wf = pd.read_csv(WF_CSV)
    cm = pd.read_csv(CM_CSV)

    # Panel a: % total fluorescence variance explained by per-FOV negative-cell median baseline
    mks_a = ["CD19", "CD56", "HLA-DR", "CD123", "CD3", "CD14", "CD16"]
    d0 = [100.0 * float(d1[(d1["draw"] == 0) & (d1["marker"] == m)]["r2_fov_neg_med_all"].iloc[0]) for m in mks_a]
    d1_vals = [100.0 * float(d1[(d1["draw"] == 1) & (d1["marker"] == m)]["r2_fov_neg_med_all"].iloc[0]) for m in mks_a]

    # Panel b: Pooled vs Within-FOV Pearson r vs Empirical Unstained-Null Label Ceiling
    mks_b = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    wf_p = wf.pivot(index="arm", columns="marker", values="r_pooled")
    wf_w = wf.pivot(index="arm", columns="marker", values="r_within_fov")
    new_arm = "N168+N169 + ViT-All4 [lin]"
    base_arm = "E14-wcls0 [reg]"
    b_series = {
        "Baseline (Pooled)": [float(wf_p.loc[base_arm, m]) for m in mks_b],
        "Newest Ens. (Pooled)": [float(wf_p.loc[new_arm, m]) for m in mks_b],
        "Newest Ens. (Within-FOV)": [float(wf_w.loc[new_arm, m]) for m in mks_b],
        "Unstained-Null Ceiling": [float(ceil.loc[f"single:{m}", "rmax_mean_primary"]) for m in mks_b],
    }

    # Panel c: B-cell prediction breakdown (Global vs Clean-FOV consensus gates)
    pred_cols = ["B", "NK", "T", "Neutro", "Mono", "Baso/pDC"]
    b_glob = [
        100.0 * float(cm[(cm["arm"] == new_arm) & (cm["gate"] == "global") & (cm["true"] == "B") & (cm["pred"] == p)]["recall"].iloc[0])
        for p in pred_cols
    ]
    b_cln = [
        100.0 * float(cm[(cm["arm"] == new_arm) & (cm["gate"] == "clean_fov") & (cm["true"] == "B") & (cm["pred"] == p)]["recall"].iloc[0])
        for p in pred_cols
    ]

    pal_a = pfig.colors(["Blood Draw 1", "Blood Draw 2"], baseline=["Blood Draw 1"], primary="Blood Draw 2", root=ROOT, persist=False)
    pal_b = pfig.colors(
        list(b_series.keys()),
        baseline=["Baseline (Pooled)"],
        primary="Newest Ens. (Within-FOV)",
        root=ROOT,
        persist=False,
    )
    pal_c = pfig.colors(["Global Gates", "Clean-FOV Gates"], baseline=["Global Gates"], primary="Clean-FOV Gates", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=96, slide_mm="full", width_ratios=(1.0, 1.25, 0.95))
        k = pfig.K

        # Panel a
        x0 = np.arange(len(mks_a))
        w0 = 0.35
        ax0.bar(x0 - 0.5 * w0, d0, width=w0, color=pal_a[0], edgecolor="black", linewidth=0.45 * k, label="Blood Draw 1")
        ax0.bar(x0 + 0.5 * w0, d1_vals, width=w0, color=pal_a[1], edgecolor="black", linewidth=0.45 * k, label="Blood Draw 2")
        ax0.set(ylabel="Label variance from FOV baseline (%)", ylim=(0.0, 56.0), xticks=x0)
        ax0.set_xticklabels(mks_a, rotation=28, ha="right")
        ax0.legend(loc="upper right", frameon=False)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        x1 = np.arange(len(mks_b))
        w1 = 0.20
        for idx, (lbl, vals) in enumerate(b_series.items()):
            off = (idx - 1.5) * w1
            ax1.bar(x1 + off, vals, width=w1, color=pal_b[idx], edgecolor="black", linewidth=0.4 * k, label=lbl)
        ax1.axhline(0.80, color="#DC2626", linestyle="--", linewidth=0.9 * k, label="Target r = 0.80")
        ax1.set(ylabel="Cross-draw Pearson r", ylim=(0.35, 1.26), xticks=x1)
        ax1.set_xticklabels(mks_b, rotation=28, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        x2 = np.arange(len(pred_cols))
        w2 = 0.35
        ax2.bar(x2 - 0.5 * w2, b_glob, width=w2, color=pal_c[0], edgecolor="black", linewidth=0.45 * k, label="Global Gates")
        ax2.bar(x2 + 0.5 * w2, b_cln, width=w2, color=pal_c[1], edgecolor="black", linewidth=0.45 * k, label="Clean-FOV Gates")
        ax2.set(ylabel="B-cell predicted class share (%)", ylim=(0.0, 78.0), xticks=x2)
        ax2.set_xticklabels(pred_cols, rotation=28, ha="right")
        ax2.legend(loc="upper right", frameon=False)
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
        stem=str(OUT / "BSCCM_fov_noise_and_label_ceilings"),
        venue="nature",
        fig_no="32",
        source=[
            str(D1_CSV.relative_to(ROOT)),
            str(CEIL_CSV.relative_to(ROOT)),
            str(WF_CSV.relative_to(ROOT)),
            str(CM_CSV.relative_to(ROOT)),
        ],
        title="Field-of-view staining background dominates sparse-marker variance, bounds pooled correlation ceilings, and explains B-cell confusion.",
        claim=(
            f"Per-field-of-view (FOV) negative-cell staining-baseline drift accounts for {d0[0]:.1f}% (Draw 1) and {d1_vals[0]:.1f}% (Draw 2) of total "
            f"CD19 fluorescence variance and {d0[1]:.1f}% / {d1_vals[1]:.1f}% of CD56 variance, versus under 1.0% for abundant CD16. "
            f"Unstained-slide empirical noise bounds pooled correlation ceilings below 0.80 on CD19 (r_max={b_series['Unstained-Null Ceiling'][0]:.3f}) "
            f"and CD56 (r_max={b_series['Unstained-Null Ceiling'][2]:.3f}), whereas removing held-out FOV offsets lifts the newest ensemble from "
            f"{b_series['Newest Ens. (Pooled)'][0]:.3f} to {b_series['Newest Ens. (Within-FOV)'][0]:.3f} on CD19 and "
            f"{b_series['Newest Ens. (Pooled)'][2]:.3f} to {b_series['Newest Ens. (Within-FOV)'][2]:.3f} on CD56. "
            f"Evaluating with clean-FOV consensus gates cuts spurious B-cell to neutrophil predictions from {b_glob[3]:.1f}% to {b_cln[3]:.1f}% "
            f"and raises B-cell recall from {b_glob[0]:.1f}% to {b_cln[0]:.1f}%."
        ),
        method=(
            "FOV variance decomposition computes ordinary R^2 of the per-FOV negative-cell median on raw BSCCM single-stain targets. "
            "Empirical reliability ceilings estimate 1 - var(null)/var(stained) using unstained control slides processed through the exact label pipeline. "
            "Within-FOV Pearson r residualizes both predictions and labels by their per-FOV mean for FOVs with at least three stained cells."
        ),
        params={
            "CD19 FOV Drift": f"Draw 1={d0[0]:.1f}%, Draw 2={d1_vals[0]:.1f}%, ceiling r_max={b_series['Unstained-Null Ceiling'][0]:.3f}, within-FOV r={b_series['Newest Ens. (Within-FOV)'][0]:.3f}",
            "CD56 FOV Drift": f"Draw 1={d0[1]:.1f}%, Draw 2={d1_vals[1]:.1f}%, ceiling r_max={b_series['Unstained-Null Ceiling'][2]:.3f}, within-FOV r={b_series['Newest Ens. (Within-FOV)'][2]:.3f}",
            "B-cell Gating Shift": f"B recall {b_glob[0]:.1f}% -> {b_cln[0]:.1f}%, B->Neutro {b_glob[3]:.1f}% -> {b_cln[3]:.1f}%",
        },
        panels={
            "a": {
                "legend": "Percentage of total single-stain fluorescence variance explained by the per-FOV negative-cell median baseline across Blood Draws 1 and 2.",
                "why": "Quantifies directly why raw pooled CD19 and CD56 labels are strongly confounded by FOV-level background offsets.",
            },
            "b": {
                "legend": "Cross-draw Pearson r across all eight surface markers comparing baseline pooled, newest pooled, newest within-FOV, and empirical unstained-null ceilings.",
                "why": "Separates true label-limited ceilings on CD19 and CD56 from model-limited headroom on HLA-DR and CD123.",
            },
            "c": {
                "legend": "Distribution of predicted lineages for gated B cells under raw global thresholding versus clean-FOV consensus gating.",
                "why": "Explains the apparent B-to-neutrophil confusion artifact and confirms residual B-cell confusions lie within other lymphocyte classes.",
            },
        },
        arrangement="Three-panel analysis moving from FOV baseline variance (a), through per-marker correlation versus unstained-null ceilings (b), to clean-FOV B-cell gating (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_fov_noise_and_label_ceilings")


if __name__ == "__main__":
    main()
