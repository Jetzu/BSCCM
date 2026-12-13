"""Origin: cc (Claude Code, 2026-12-13) - Complete 2x4 6-lineage confusion matrix grid across ALL 8 BSCCM pairing regimes.
Purpose: Deliver BSCCM_N145_pairing_confusion_grid to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ showing ALL 8
BSCCM 6-lineage confusion matrices: Paired (1 cell), Bag (4), Unpaired FOV (~8), Bag (16), Bag (64),
Bag (256), Whole slide (~26k), and Disjoint halves (not 1-1).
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
        ("bag4", "Unpaired bag (4, 61.5%)"),
        ("bagfov", "Unpaired FOV (~8, 59.0%)"),
        ("bag16", "Unpaired bag (16, 57.0%)"),
        ("bag64", "Unpaired bag (64, 28.2%)"),
        ("bag256", "Unpaired bag (256, 19.1%)"),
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
        fig, axes = pfig.figure(2, 4, height_mm=132, slide_mm="full")
        axes_flat = axes.ravel()
        for k, (arm, lbl) in enumerate(panels):
            ax = axes_flat[k]
            row_labels = LINEAGES if (k % 4 == 0) else [""] * 6
            col_labels = LINEAGES if (k >= 4) else [""] * 6
            cb = pfig.heatmap(
                ax,
                mats[arm],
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
            ax.set_xlabel(lbl)
            if k % 4 == 0:
                ax.set_ylabel("True gated lineage")
            if k >= 4:
                ax.tick_params(axis="x", labelrotation=28)
        return fig

    panels_meta = {}
    for lt, (arm, lbl) in zip("abcdefgh", panels, strict=True):
        panels_meta[lt] = {
            "legend": f"Row-normalised 6-lineage confusion matrix for {lbl} (summed across Test Draw 0 and Test Draw 1).",
            "why": f"Shows full per-lineage prediction structure under {lbl}.",
        }

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N145_pairing_confusion_grid"),
        venue="nature",
        fig_no="11",
        source=[str(CM_CSV.relative_to(ROOT))],
        title="All eight BSCCM pairing confusion matrices show intact six-lineage recovery through 16-cell bags before collapse at 64 cells and disjoint halves.",
        claim=(
            "Across all eight evaluated BSCCM pairing regimes, Paired 1-cell (63.5%), Bag 4 (61.5%), Natural FOV ~8 cells (59.0%), "
            "and Bag 16 (57.0%) preserve clean six-lineage diagonal recall before collapsing across Bag 64 (28.2%), Bag 256 (19.1%), "
            "Whole-slide (~26k cells, 9.0%), and constant-mix Disjoint halves (not 1-1, 9.1%)."
        ),
        method=(
            "Standardized-argmax 6-lineage confusion matrices (all-stained protocol) evaluated on held-out Draw-0/Draw-1 "
            "split-2 cells (raw counts summed across Test Draw 0 and Test Draw 1, row-normalised to 100%) for single-stain "
            "BSCCM ConvNeXt-B models trained under exact 1-D Wasserstein-2 plus bag-mean loss."
        ),
        params={lbl: f"{np.diag(mats[arm]).mean():.1f}%" for arm, lbl in panels},
        panels=panels_meta,
        arrangement="Top row (a-d) displays all intact regimes from Paired (1 cell) through 16-cell bags; bottom row (e-h) displays all four collapse regimes through Disjoint halves (not 1-1).",
    )
    print("DELIVERED N145 CONFUSION GRID TO:", OUT / "BSCCM_N145_pairing_confusion_grid")


if __name__ == "__main__":
    main()
