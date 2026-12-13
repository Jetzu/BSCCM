"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N145 Scenario A & B1 BSCCM bag sweep.
Purpose: Deliver BSCCM_N145_pairing_bag_sweep to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Single-stain BSCCM regression (mean8, min8) and Helma 6-lineage mean recall across bag sizes
    (Bag 1 paired, Bag 4, Bag FOV ~8, Bag 16, Bag 64, Bag 256, Bag slide, and B1 disjoint negative control).
  - Panel b: Per-direction (b10 vs b01) mean8 trajectories showing 90.2% retention at natural FOV bags.
  - Panel c: Per-marker Pearson r matrix (8 markers x 6 regimes) showing phase transition above bag=16 and
    total non-identifiability under constant-composition disjoint halves (B1).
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
SC_CSV = RES / "BSCCM_n145_bsccm_scores.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    order = ["bag1", "bag4", "bagfov", "bag16", "bag64", "bag256", "bagslide", "b1disjoint"]
    xlabels = ["Paired (1 cell)", "Bag (4)", "FOV (~8)", "Bag (16)", "Bag (64)", "Bag (256)", "Slide (~26k)", "Disjoint (not 1-1)"]

    mean8 = [float(sc.loc[a, "mean8"]) for a in order]
    min8 = [float(sc.loc[a, "min8"]) for a in order]
    helma = [float(sc.loc[a, "helma_rec_sum"]) for a in order]
    b10 = [float(sc.loc[a, "mean8_b10"]) for a in order]
    b01 = [float(sc.loc[a, "mean8_b01"]) for a in order]
    bag1_80 = 0.80 * mean8[0]

    hm_arms = ["bag1", "bagfov", "bag16", "bag64", "bagslide", "b1disjoint"]
    hm_cols = ["Paired (1)", "FOV (~8)", "Bag (16)", "Bag (64)", "Slide", "Disjoint"]
    hm_markers = ["CD16", "CD14", "CD3", "CD45", "CD56", "CD123", "HLA-DR", "CD19"]
    M = sc.loc[hm_arms, hm_markers].to_numpy(dtype=float).T  # (8, 6)

    pal = pfig.colors(["Worst-marker r (CD19)", "Lineage recall", "Mean 8-marker r", "Test Draw 1"], root=ROOT, persist=False)
    cmap_hm = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=86, slide_mm="full", width_ratios=(1.1, 1.0, 1.15))

        x = np.arange(len(order))
        ax0.plot(x, mean8, "-o", color=pal[2], lw=1.6, ms=4.5, label="Mean 8-marker r")
        ax0.plot(x, helma, "-s", color=pal[1], lw=1.5, ms=4.2, label="6-lineage recall")
        ax0.plot(x, min8, "-^", color=pal[0], lw=1.4, ms=4.2, label="Worst-marker r (CD19)")
        ax0.axhline(bag1_80, ls="--", lw=0.85, color="#555555", label=f"80% paired bar ({bag1_80:.3f})")
        ax0.axhline(0.0, ls=":", lw=0.7, color="#888888")
        ax0.set_xticks(x)
        ax0.set_xticklabels(xlabels, rotation=28, ha="right")
        ax0.set(ylabel="Pearson r or lineage recall", ylim=(-0.72, 0.72))
        ax0.legend(frameon=False, loc="lower left")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        ax1.plot(x, b10, "-o", color=pal[2], lw=1.6, ms=4.5, label="Test Draw 0")
        ax1.plot(x, b01, "-s", color=pal[3], lw=1.6, ms=4.5, label="Test Draw 1")
        ax1.axhline(0.0, ls=":", lw=0.7, color="#888888")
        ax1.set_xticks(x)
        ax1.set_xticklabels(xlabels, rotation=28, ha="right")
        ax1.set(ylabel="Per-direction mean 8-marker r", ylim=(-0.20, 0.72))
        ax1.legend(frameon=False, loc="lower left")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        pfig.heatmap(ax2, M, hm_markers, hm_cols, cmap=cmap_hm, vmin=-0.5, vmax=0.95, label="Pearson r", values="{:.2f}")
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N145_pairing_bag_sweep"),
        venue="nature",
        fig_no="10",
        source=[str(SC_CSV.relative_to(ROOT))],
        title="One-dimensional Wasserstein bag matching preserves 90.2% of paired signal within FOVs before collapsing at whole-slide and disjoint splits.",
        claim=(
            "Matching bag means and 1D Wasserstein-2 quantiles on unlabelled BSCCM single-stain FOV bags (~8 cells/FOV) "
            "retains 90.2% of paired mean 8-marker correlation (0.5827 vs 0.6459), 93.0% of 6-lineage recall (0.5903 vs 0.6349), "
            "and pairwise AUROC = 0.8998, before collapsing between 64-cell bags (0.3272) and whole-slide (-0.0019) or disjoint "
            "unpaired halves (not 1-1: mean 8-marker r = -0.0651, lineage recall = 0.0910)."
        ),
        method=(
            "ConvNeXt-B models (400-epoch SSL, plain MSE recipe) trained strictly on single-stain BSCCM slides (no cell-class "
            "gates) under Paired (1 cell), random unpaired bags (4, 16, 64, 256 cells), natural FOV bags (~8 cells), whole-slide "
            "bags (~26k cells), and disjoint FOV halves (not 1-1: 25% images from Half 1 matched to 50% labels from Half 2). "
            "Evaluated on held-out split-2 Draw-0/Draw-1 cells using standardized-argmax 6-lineage definitions."
        ),
        params={
            "Paired (1 cell)": "Worst-marker r=0.3834, Mean 8-marker r=0.6459, Lineage recall=0.6349, Pairwise AUROC=0.9022",
            "Unpaired FOV (~8 cells)": "Worst-marker r=0.2720, Mean 8-marker r=0.5827 (90.2%), Lineage recall=0.5903, Pairwise AUROC=0.8998",
            "64-cell bag -> slide": "Mean 8-marker r=0.3272 -> -0.0019, Lineage recall=0.2821 -> 0.0895",
            "Disjoint halves (not 1-1)": "Worst-marker r=-0.6536, Mean 8-marker r=-0.0651, Lineage recall=0.0910",
        },
        panels={
            "a": {
                "legend": "Overall Mean 8-marker Pearson r, Worst-marker r (CD19), and summed 6-lineage recall versus unpaired bag size and disjoint halves (not 1-1). Dashed line marks 80% retention of Paired (1-cell) Mean 8-marker r (0.517).",
                "why": "Locates the critical identifiability phase transition between natural FOV bags and 64-cell bags.",
            },
            "b": {
                "legend": "Cross-draw Mean 8-marker Pearson r resolved separately by Test Draw 0 and Test Draw 1.",
                "why": "Confirms that FOV-level bag retention holds symmetrically across both donor acquisitions.",
            },
            "c": {
                "legend": "Per-marker mean Pearson r matrix across regimes from Paired (1 cell) through Disjoint halves (not 1-1).",
                "why": "Shows abundant markers (CD16 0.87, CD14 0.81, CD3 0.74) tolerate small bags while constant-composition disjoint halves fail universally.",
            },
        },
        arrangement="Panel a shows overall pairing decay curves, panel b splits by test blood draw, and panel c resolves individual surface markers.",
    )
    print("DELIVERED:", OUT / "BSCCM_N145_pairing_bag_sweep")


if __name__ == "__main__":
    main()
