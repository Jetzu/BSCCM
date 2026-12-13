"""Origin: cc (Claude Code, 2026-12-13) - Complete 2x4 confusion-matrix grid for ALL 7 not-1-to-1 unpaired S-BIAD452 LODO regimes.
Purpose: Deliver BSCCM_unpaired_not1to1_confusion to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ showing ALL 7
row-normalised 5-lineage confusion matrices summed across all 3 unseen S-BIAD452 donors:
  Paired (1-to-1), Constant mix (K=1), Varied K=4, K=16, K=64 aliquots, K=16 + 1% paired, and K=16 + 5% paired.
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

CM_CSV = RES / "BSCCM_n145_b2_cm5.csv"
SUM_CSV = RES / "BSCCM_n145_b2_summary.csv"
LIN5 = ["T", "B", "NK", "Mono", "Neutro"]


def main():
    df = pd.read_csv(CM_CSV)
    sc = pd.read_csv(SUM_CSV).set_index("arm")

    panels = [
        ("paired", "Paired 1-to-1"),
        ("k1", "Const. mix (K=1)"),
        ("k4", "Unpaired K=4 aliq."),
        ("k16", "Unpaired K=16 aliq."),
        ("k64", "Unpaired K=64 aliq."),
        ("k16_a1", "K=16 + 1% paired"),
        ("k16_a5", "K=16 + 5% paired"),
    ]
    mats = {}
    bals = {}
    for arm, _ in panels:
        sub = df[df["arm"] == arm]
        M = np.zeros((5, 5), dtype=float)
        for i, t in enumerate(LIN5):
            for j, p in enumerate(LIN5):
                v = sub[(sub["true"] == t) & (sub["pred"] == p)]["row_pct"]
                M[i, j] = float(v.iloc[0]) if len(v) else np.nan
        mats[arm] = M
        bals[arm] = 100.0 * float(sc.loc[arm, "bal_acc5"])

    def build():
        fig, placeholder = pfig.figure(height_mm=132, slide_mm="full")
        placeholder.remove()
        grid = fig.add_gridspec(2, 4)

        axes = []
        for k, (arm, label) in enumerate(panels):
            r, c = divmod(k, 4)
            ax = fig.add_subplot(grid[r, c])
            axes.append(ax)
            row_labels = LIN5 if c == 0 else [""] * 5
            col_labels = LIN5 if (r == 1 or k == 3) else [""] * 5
            show_cb = (c == 3) or (k == len(panels) - 1)
            cb = pfig.heatmap(
                ax,
                mats[arm],
                row_labels,
                col_labels,
                cmap=pfig.cmap("house", kind="seq"),
                vmin=0.0,
                vmax=100.0,
                label="Row %" if show_cb else None,
                values="{:.1f}",
            )
            if not show_cb and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{label} ({bals[arm]:.1f}%)")
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if col_labels[0]:
                ax.tick_params(axis="x", labelrotation=28)

        for lt, ax in zip("abcdefg", axes, strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    panels_meta = {}
    for lt, (arm, label) in zip("abcdefg", panels, strict=True):
        panels_meta[lt] = {
            "legend": f"Row-normalised 5-lineage unseen-donor confusion matrix for {label} ({bals[arm]:.1f}% balanced acc., summed across 3 held-out donors).",
            "why": f"Shows complete unseen-donor class breakdown under {label}.",
        }

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_unpaired_not1to1_confusion"),
        venue="nature",
        fig_no="15",
        source=[str(CM_CSV.relative_to(ROOT)), str(SUM_CSV.relative_to(ROOT))],
        title="All seven unseen-donor S-BIAD452 confusion matrices trace recovery from constant-mix failure to shifted aliquots and sparse paired anchors.",
        claim=(
            f"Showing all seven evaluated S-BIAD452 leave-one-donor-out cases (disjoint cell pools across n = 3 unseen donors): "
            f"constant-mix K=1 collapses ({bals['k1']:.1f}% vs {bals['paired']:.1f}% paired), pure aliquot shifts recover across "
            f"K=4 ({bals['k4']:.1f}%), K=16 ({bals['k16']:.1f}%), and K=64 ({bals['k64']:.1f}%), and adding 1%-5% paired anchors "
            f"restores crisp five-lineage diagonal structure ({bals['k16_a1']:.1f}% and {bals['k16_a5']:.1f}%)."
        ),
        method=(
            "ConvNeXt-B models trained with leave-one-donor-out cross-validation across all three S-BIAD452 donors (brightfield, "
            "side scatter, darkfield; 9 markers) under 100% paired supervision or Sinkhorn optimal-transport matching between "
            "disjoint image and marker pools across K = 1, 4, 16, or 64 aliquots (with 0%, 1%, or 5% paired anchors). Confusion "
            "counts sum unseen-donor predictions across all three held-out donors using source-frozen GMM valley gates and "
            "standardized argmax over T (CD3), B (CD19), NK (CD56), Mono (CD14), and Neutro (CD15)."
        ),
        params={label: f"5-lineage bal. acc.={bals[arm]:.1f}%" for arm, label in panels},
        panels=panels_meta,
        arrangement="Top row (a-d) spans Paired 1-to-1, Constant K=1, K=4, and K=16; bottom row (e-g) covers K=64, K=16+1% paired, and K=16+5% paired.",
    )
    print("DELIVERED:", OUT / "BSCCM_unpaired_not1to1_confusion")


if __name__ == "__main__":
    main()
