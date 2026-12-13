"""Origin: cc (Claude Code, 2026-12-13) - 5-lineage unseen-donor confusion matrices for not-1-to-1 unpaired S-BIAD452 LODO.
Purpose: Deliver BSCCM_unpaired_not1to1_confusion to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ showing 2x3
row-normalised 5-lineage confusion matrices summed across all 3 unseen S-BIAD452 donors for:
  a) Paired (1-to-1)
  b) Unpaired, constant mix (K=1)
  c) Unpaired, K=4 shifted aliquots
  d) Unpaired, K=16 shifted aliquots
  e) Unpaired, K=16 + 1% paired anchors
  f) Unpaired, K=16 + 5% paired anchors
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
        ("k1", "Unpaired, const. mix (K=1)"),
        ("k4", "Unpaired, K=4 aliquots"),
        ("k16", "Unpaired, K=16 aliquots"),
        ("k16_a1", "Unpaired, K=16 + 1% paired"),
        ("k16_a5", "Unpaired, K=16 + 5% paired"),
    ]
    mats = {}
    bals = {}
    for arm, label in panels:
        sub = df[df["arm"] == arm]
        M = np.zeros((5, 5), dtype=float)
        for i, t in enumerate(LIN5):
            for j, p in enumerate(LIN5):
                v = sub[(sub["true"] == t) & (sub["pred"] == p)]["row_pct"]
                M[i, j] = float(v.iloc[0]) if len(v) else np.nan
        mats[arm] = M
        bals[arm] = 100.0 * float(sc.loc[arm, "bal_acc5"])

    def build():
        fig, axes = pfig.figure(2, 3, height_mm=138, slide_mm="full")
        axes_flat = axes.ravel()
        for k, (arm, label) in enumerate(panels):
            ax = axes_flat[k]
            row_labels = LIN5 if (k % 3 == 0) else [""] * 5
            col_labels = LIN5 if (k >= 3) else [""] * 5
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
            ax.set_xlabel(f"{label} ({bals[arm]:.1f}%)")
            if k % 3 == 0:
                ax.set_ylabel("True gated lineage")
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_unpaired_not1to1_confusion"),
        venue="nature",
        fig_no="15",
        source=[str(CM_CSV.relative_to(ROOT)), str(SUM_CSV.relative_to(ROOT))],
        title="Composition-shifted aliquots and sparse paired anchors restore five-lineage diagonal structure under completely unpaired training.",
        claim=(
            f"Under leave-one-donor-out evaluation across three ImageStream donors (S-BIAD452, completely disjoint label-free "
            f"and fluorescence cell pools), single-pool constant-mix unpaired training (K = 1) achieves only {bals['k1']:.1f}% "
            f"five-lineage balanced accuracy (vs {bals['paired']:.1f}% paired), whereas splitting training cells into K = 16 "
            f"composition-varying aliquots restores {bals['k16']:.1f}% balanced accuracy and adding 5% paired cells recovers {bals['k16_a5']:.1f}%."
        ),
        method=(
            "ConvNeXt-B models trained with leave-one-donor-out cross-validation across all three S-BIAD452 donors (brightfield, "
            "side scatter, darkfield; 9 markers) under 100% paired supervision or Sinkhorn optimal-transport matching between "
            "disjoint image and marker pools across K composition-shifted aliquots (0%, 1%, or 5% paired anchors). Confusion "
            "counts sum unseen-donor predictions across all three held-out donors using source-frozen GMM valley gates and "
            "standardized argmax over T (CD3), B (CD19), NK (CD56), Mono (CD14), and Neutro (CD15)."
        ),
        params={
            "Paired 1-to-1": f"5-lineage bal. acc.={bals['paired']:.1f}%",
            "Constant mix (K=1)": f"5-lineage bal. acc.={bals['k1']:.1f}%",
            "K=4 / K=16 aliquots": f"5-lineage bal. acc.={bals['k4']:.1f}% / {bals['k16']:.1f}%",
            "K=16 + 1% / +5% paired": f"5-lineage bal. acc.={bals['k16_a1']:.1f}% / {bals['k16_a5']:.1f}%",
        },
        panels={
            "a": {"legend": "Row-normalised 5-lineage unseen-donor confusion matrix for 100% paired supervision across 3 S-BIAD452 donors.", "why": "Sets the supervised leave-one-donor-out upper bound."},
            "b": {"legend": "Row-normalised 5-lineage confusion matrix for completely unpaired disjoint pools with constant cell-type mix (K = 1).", "why": "Illustrates severe non-identifiability when cell pools share identical composition."},
            "c": {"legend": "Row-normalised 5-lineage confusion matrix for unpaired matching across K = 4 composition-shifted aliquots.", "why": "Shows emergence of major Neutrophil, Monocyte, and T-cell diagonals from mild aliquot variation."},
            "d": {"legend": "Row-normalised 5-lineage confusion matrix for unpaired matching across K = 16 composition-shifted aliquots.", "why": "Shows further sharpening across B and NK cells without paired anchors."},
            "e": {"legend": "Row-normalised 5-lineage confusion matrix for K = 16 unpaired aliquots plus 1% paired anchor cells.", "why": "Tests whether a minimal 1% paired calibration sample anchors rare lineages."},
            "f": {"legend": "Row-normalised 5-lineage confusion matrix for K = 16 unpaired aliquots plus 5% paired anchor cells.", "why": "Demonstrates near-paired recovery using mostly unpaired disjoint data."},
        },
        arrangement="Top row (a-c) spans Paired 1-to-1 through K=4 aliquots; bottom row (d-f) tracks recovery across K=16 aliquots and sparse 1%-5% paired anchors.",
    )
    print("DELIVERED:", OUT / "BSCCM_unpaired_not1to1_confusion")


if __name__ == "__main__":
    main()
