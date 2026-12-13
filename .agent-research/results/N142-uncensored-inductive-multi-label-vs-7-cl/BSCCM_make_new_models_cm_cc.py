"""Origin: cc (Claude Code, 2026-12-13) - Uncensored 6-lineage confusion matrices across 8 BSCCM models.
Purpose: Deliver BSCCM_new_models_confusion_matrices (2x4) to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ comparing:
  a) 14-model baseline (reg.)
  b) 5-model plain ens. (reg.)
  c) Reg. ConvNeXt-B (reg.)
  d) Logit-adj. multi-label (lin.)
  e) Dual-zoom + ResMLP (lin.)
  f) OOF distillation (lin.)
  g) Full-FOV MLP ConvNeXt-L (lin.)
  h) 3-ConvNeXt MLP ens. (lin.)
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
CM143 = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_confusion.csv"
SC143 = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_scores.csv"
CM148 = ROOT / ".agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_confusion.csv"
SC148 = ROOT / ".agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_scores.csv"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
LINEAGES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    df = pd.concat([pd.read_csv(CM143), pd.read_csv(CM148)], ignore_index=True).drop_duplicates(subset=["arm", "head", "true", "pred"], keep="last")
    sc143 = pd.read_csv(SC143).set_index("arm")
    sc148 = pd.read_csv(SC148).set_index("arm")
    sc = pd.concat([sc143, sc148[~sc148.index.isin(sc143.index)]])

    panels = [
        ("E14-wcls0", "reg", "E14-wcls0", "14-model base (reg.)"),
        ("Plain-5", "reg", "Plain-5", "5-model plain (reg.)"),
        ("n137a_ens3", "reg", "n137a_ens3", "Reg. ConvNeXt-B (reg.)"),
        ("n142a_ens3", "lin", "n142a_ens3 [lin]", "Logit-adj. lin. (lin.)"),
        ("n144_ens3", "lin", "n144_ens3 [lin]", "Dual-zoom MLP (lin.)"),
        ("n143_ens3", "lin", "n143_ens3 [lin]", "OOF distil. (lin.)"),
        ("n148_cnxl_ens3", "lin", "n148_cnxl_ens3 [lin]", "Full-FOV MLP L (lin.)"),
        ("N148-ConvNeXt3", "lin", "N148-ConvNeXt3 [lin]", "3-ConvNeXt MLP (lin.)"),
    ]
    mats = {}
    bals = {}
    for arm, hk, sc_key, label in panels:
        sub = df[(df["arm"] == arm) & (df["head"] == hk)]
        M = np.zeros((6, 6), dtype=float)
        for i, t in enumerate(LINEAGES):
            for j, p in enumerate(LINEAGES):
                v = sub[(sub["true"] == t) & (sub["pred"] == p)]["recall"]
                M[i, j] = 100.0 * float(v.iloc[0]) if len(v) else np.nan
        mats[label] = M
        bals[label] = 100.0 * float(sc.loc[sc_key, "bal_raw"])

    def build():
        fig, axes = pfig.figure(2, 4, height_mm=134, slide_mm="full")
        axes_flat = axes.ravel()
        for k, (_, _, _, label) in enumerate(panels):
            ax = axes_flat[k]
            row_labels = LINEAGES if (k % 4 == 0) else [""] * 6
            col_labels = LINEAGES if (k >= 4) else [""] * 6
            cb = pfig.heatmap(
                ax,
                mats[label],
                row_labels,
                col_labels,
                cmap=pfig.cmap("house", kind="seq"),
                vmin=0.0,
                vmax=100.0,
                label="Row %" if (k % 4 == 3) else None,
                values="{:.0f}",
            )
            if k % 4 != 3 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{label}\n({bals[label]:.1f}%)")
            if k % 4 == 0:
                ax.set_ylabel("True gated lineage")
            if k >= 4:
                ax.tick_params(axis="x", labelrotation=28)
        return fig

    panels_meta = {}
    for lt, (_, _, _, label) in zip("abcdefgh", panels, strict=True):
        panels_meta[lt] = {
            "legend": f"Uncensored 6-lineage confusion matrix for {label} (balanced accuracy {bals[label]:.1f}%, two-draw mean).",
            "why": f"Shows exact per-lineage recall and confusion balance for {label}.",
        }

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_new_models_confusion_matrices"),
        venue="nature",
        fig_no="12",
        source=[str(CM143.relative_to(ROOT)), str(CM148.relative_to(ROOT)), str(SC148.relative_to(ROOT))],
        title="Calibrated multi-label and multi-backbone residual MLP models raise six-lineage balanced accuracy and rare-lineage recall without target-draw Z-scoring.",
        claim=(
            f"Evaluated without test-batch Z-scoring under floor-spike-filtered inductive GMM gates, the Logit-adjusted "
            f"multi-label ensemble achieves {bals['Logit-adj. lin. (lin.)']:.1f}% balanced accuracy (up from {bals['14-model base (reg.)']:.1f}% "
            f"14-model baseline and {bals['Reg. ConvNeXt-B (reg.)']:.1f}% Regularized ConvNeXt-B), while the 3-ConvNeXt Full-FOV MLP "
            f"calibrated ensemble hits {bals['3-ConvNeXt MLP (lin.)']:.1f}% with record macro PR-AUC (0.6931 vs 0.6810 baseline)."
        ),
        method=(
            "Per-direction (Test Draw 0 and Test Draw 1) confusion matrices on held-out split-2 cells are row-normalised to "
            "percentages over uncensored single-stain GMM valley positives (floor-clamp spike filter 0.15; MAD guard for non-CD16) "
            "and averaged across both transfer directions using raw uncalibrated argmax over six lineage outputs."
        ),
        params={label: f"6-lineage bal. acc.={bals[label]:.1f}%" for _, _, _, label in panels},
        panels=panels_meta,
        arrangement="Top row (a-d) spans marker-regression baselines through Logit-adjusted multi-label calibration; bottom row (e-h) compares Dual-zoom MLP, OOF distillation, Full-FOV MLP ConvNeXt-L, and the 3-ConvNeXt MLP calibrated ensemble.",
    )
    print("DELIVERED:", OUT / "BSCCM_new_models_confusion_matrices")


if __name__ == "__main__":
    main()
