"""Origin: cc (Claude Code, 2026-12-13) - N145 6-lineage confusion matrix grid across pairing bag regimes.
Purpose: Deliver BSCCM_N145_pairing_confusion_grid to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ showing 2x3
Helma 6-lineage confusion matrices across Paired Bag 1, Bag FOV (~8 cells), Bag 16, Bag 64, Whole slide (~26k),
and B1 disjoint cell-halves (1:2 ratio).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
CM_CSV = RES / "BSCCM_n145_bsccm_confusion.csv"
LINEAGES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    df = pd.read_csv(CM_CSV)
    df = df[df["split"] == "summed"].copy()

    panels = [
        ("bag1", "Paired (1 cell, 63.5%)"),
        ("bagfov", "Unpaired FOV (~8, 59.0%)"),
        ("bag16", "Unpaired bag (16, 57.0%)"),
        ("bag64", "Unpaired bag (64, 28.2%)"),
        ("bagslide", "Whole slide (~26k, 9.0%)"),
        ("b1disjoint", "Disjoint halves (not 1-1, 9.1%)"),
    ]
    mats = {}
    for arm, _ in panels:
        sub = df[df["arm"] == arm]
        M = np.zeros((6, 6), dtype=float)
        for i, t in enumerate(LINEAGES):
            for j, p in enumerate(LINEAGES):
                v = sub[(sub["truth"] == t) & (sub["predicted"] == p)]["row_pct"]
                M[i, j] = float(v.iloc[0]) if len(v) else np.nan
        mats[arm] = M

    def build():
        fig, axes = pfig.figure(2, 3, height_mm=138, slide_mm="full")
        axes_flat = axes.ravel()
        for k, (arm, lbl) in enumerate(panels):
            ax = axes_flat[k]
            row_labels = LINEAGES if (k % 3 == 0) else [""] * 6
            col_labels = LINEAGES if (k >= 3) else [""] * 6
            cb = pfig.heatmap(
                ax,
                mats[arm],
                row_labels,
                col_labels,
                cmap=pfig.cmap("house", kind="seq"),
                vmin=0.0,
                vmax=100.0,
                label="Row %" if (k % 3 == 2) else None,
                values="{:.1f}",
            )
            if k % 3 != 2 and cb is not None:
                cb.remove()
            ax.set_xlabel(lbl)
            if k % 3 == 0:
                ax.set_ylabel("True gated lineage")
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N145_pairing_confusion_grid"),
        venue="nature",
        fig_no="11",
        source=[str(CM_CSV.relative_to(ROOT))],
        title="Unpaired FOV bag matching preserves all six leukocyte lineages before collapsing between 64-cell bags and disjoint halves.",
        claim=(
            "Natural FOV bags (~8 cells) maintain clean diagonal structure across all six leukocyte lineages (mean recall "
            "59.0% vs 63.5% for Paired 1-cell), 16-cell bags hold 57.0%, 64-cell bags drop to 28.2%, and both whole-slide "
            "(~26k cells) and unpaired disjoint FOV halves (not 1-1) collapse to 9.0%-9.1% summed diagonal recall."
        ),
        method=(
            "Standardized-argmax 6-lineage confusion matrices (all-stained protocol) evaluated on held-out Draw-0/Draw-1 "
            "split-2 cells (raw counts summed across Test Draw 0 and Test Draw 1, row-normalised to 100%) for single-stain "
            "BSCCM ConvNeXt-B models trained under exact 1-D Wasserstein-2 plus bag-mean loss."
        ),
        params={
            "Paired (1 cell) recall": f"{np.diag(mats['bag1']).mean():.1f}% (" + ", ".join(f"{LINEAGES[i]} {mats['bag1'][i, i]:.1f}%" for i in range(6)) + ")",
            "Unpaired FOV recall": f"{np.diag(mats['bagfov']).mean():.1f}% ({100.0 * np.diag(mats['bagfov']).mean() / np.diag(mats['bag1']).mean():.1f}% of Paired 1-cell)",
            "64-cell bag -> disjoint": f"{np.diag(mats['bag64']).mean():.1f}% -> {np.diag(mats['bagslide']).mean():.1f}% (slide) / {np.diag(mats['b1disjoint']).mean():.1f}% (disjoint)",
        },
        panels={
            "a": {"legend": "Row-normalised 6-lineage confusion matrix for Paired (1-cell) baseline (summed across Test Draw 0 and Draw 1).", "why": "Establishes single-stain paired baseline."},
            "b": {"legend": "Row-normalised 6-lineage confusion matrix for Unpaired natural FOV bags (~8 cells per FOV, summed).", "why": "Shows 93.0% lineage-recall retention without per-cell labels."},
            "c": {"legend": "Row-normalised 6-lineage confusion matrix for Unpaired 16-cell bags (summed across both test draws).", "why": "Tests moderate random pooling beyond FOV structure."},
            "d": {"legend": "Row-normalised 6-lineage confusion matrix for Unpaired 64-cell bags showing cross-lineage washout.", "why": "Marks onset of cross-lineage washout (28.2% recall)."},
            "e": {"legend": "Row-normalised 6-lineage confusion matrix for Unpaired whole-slide bags (~26k cells per slide).", "why": "Demonstrates trivial prior prediction on whole slides."},
            "f": {"legend": "Row-normalised 6-lineage confusion matrix for Unpaired disjoint FOV-half pools (not 1-1, 1:2 cell ratio).", "why": "Verifies non-identifiability under constant single-donor composition."},
        },
        arrangement="Top row (a-c) tracks intact recovery from Paired (1 cell) through 16-cell bags; bottom row (d-f) tracks regime collapse through disjoint halves (not 1-1).",
    )
    print("DELIVERED N145 CONFUSION GRID TO:", OUT / "BSCCM_N145_pairing_confusion_grid")


if __name__ == "__main__":
    main()
