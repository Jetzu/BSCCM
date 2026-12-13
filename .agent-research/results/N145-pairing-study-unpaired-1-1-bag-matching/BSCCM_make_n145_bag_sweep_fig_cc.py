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
    xlabels = ["Bag 1", "Bag 4", "FOV (~8)", "Bag 16", "Bag 64", "Bag 256", "Slide", "B1 disj."]

    mean8 = [float(sc.loc[a, "mean8"]) for a in order]
    min8 = [float(sc.loc[a, "min8"]) for a in order]
    helma = [float(sc.loc[a, "helma_rec_sum"]) for a in order]
    b10 = [float(sc.loc[a, "mean8_b10"]) for a in order]
    b01 = [float(sc.loc[a, "mean8_b01"]) for a in order]
    bag1_80 = 0.80 * mean8[0]

    hm_arms = ["bag1", "bagfov", "bag16", "bag64", "bagslide", "b1disjoint"]
    hm_cols = ["Bag 1", "FOV", "Bag 16", "Bag 64", "Slide", "B1 disj."]
    hm_markers = ["CD16", "CD14", "CD3", "CD45", "CD56", "CD123", "HLA-DR", "CD19"]
    M = sc.loc[hm_arms, hm_markers].to_numpy(dtype=float).T  # (8, 6)

    pal = pfig.colors(["min8", "helma", "mean8", "b01"], root=ROOT, persist=False)
    cmap_hm = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=86, slide_mm="full", width_ratios=(1.1, 1.0, 1.15))

        x = np.arange(len(order))
        ax0.plot(x, mean8, "-o", color=pal[2], lw=1.6, ms=4.5, label="mean8 (8 markers)")
        ax0.plot(x, helma, "-s", color=pal[1], lw=1.5, ms=4.2, label="Helma 6-lin recall")
        ax0.plot(x, min8, "-^", color=pal[0], lw=1.4, ms=4.2, label="min8 (CD19)")
        ax0.axhline(bag1_80, ls="--", lw=0.85, color="#555555", label=f"80% Bag 1 bar ({bag1_80:.3f})")
        ax0.axhline(0.0, ls=":", lw=0.7, color="#888888")
        ax0.set_xticks(x)
        ax0.set_xticklabels(xlabels, rotation=28, ha="right")
        ax0.set(ylabel="Pearson r or lineage recall", ylim=(-0.72, 0.72))
        ax0.legend(frameon=False, loc="lower left")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        ax1.plot(x, b10, "-o", color=pal[2], lw=1.6, ms=4.5, label="b10 (test draw 0)")
        ax1.plot(x, b01, "-s", color=pal[3], lw=1.6, ms=4.5, label="b01 (test draw 1)")
        ax1.axhline(0.0, ls=":", lw=0.7, color="#888888")
        ax1.set_xticks(x)
        ax1.set_xticklabels(xlabels, rotation=28, ha="right")
        ax1.set(ylabel="Per-direction mean8 Pearson r", ylim=(-0.20, 0.72))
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
            "retains 90.2% of paired mean8 correlation (0.5827 vs 0.6459), 93.0% of Helma 6-lineage recall (0.5903 vs 0.6349), "
            "and pair_mean = 0.8998, before collapsing between bag=64 (0.3272) and whole-slide (mean8 = -0.0019) or disjoint "
            "cell-halves B1 (mean8 = -0.0651, Helma recall = 0.0910)."
        ),
        method=(
            "ConvNeXt-B400 models (seed 0, plain MSE recipe) trained strictly on single-stain BSCCM slides (no cls3/cls10 gates) "
            "under paired bag=1, random bags (4, 16, 64, 256), natural FOV bags (~8 cells), whole-slide bags (~26k cells), and "
            "disjoint FOV halves (Scenario B1: 25% images from Half 1 matched to 50% labels from Half 2). Evaluated on held-out "
            "split-2 Draw-0/Draw-1 cells using exact Helma 6-lineage definitions."
        ),
        params={
            "bag=1 (paired ctrl)": "min8=0.3834, mean8=0.6459, Helma recall=0.6349, pair_mean=0.9022",
            "bag=FOV (~8 cells)": "min8=0.2720, mean8=0.5827 (90.2%), Helma recall=0.5903, pair_mean=0.8998",
            "bag=64 -> slide": "mean8=0.3272 -> -0.0019, Helma recall=0.2821 -> 0.0895",
            "B1 disjoint halves": "min8=-0.6536, mean8=-0.0651, Helma recall=0.0910",
        },
        panels={
            "a": {
                "legend": "Overall 8-marker mean Pearson r, min8 (CD19), and summed Helma 6-lineage recall versus bag size and B1 disjoint halves. Dashed line marks 80% retention of paired Bag 1 mean8 (0.517).",
                "why": "Locates the critical identifiability phase transition between natural FOV bags and bag size 64.",
            },
            "b": {
                "legend": "Cross-draw mean8 Pearson r resolved separately by test draw 0 (b10) and test draw 1 (b01).",
                "why": "Confirms that FOV-level bag retention holds symmetrically across both donor acquisitions.",
            },
            "c": {
                "legend": "Per-marker mean Pearson r matrix across regimes from paired Bag 1 through disjoint Scenario B1.",
                "why": "Shows abundant markers (CD16 0.87, CD14 0.81, CD3 0.74) tolerate small bags while constant-composition disjoint halves fail universally.",
            },
        },
        arrangement="Panel a shows overall pairing decay curves, panel b splits by test blood draw, and panel c resolves individual surface markers.",
    )
    print("DELIVERED:", OUT / "BSCCM_N145_pairing_bag_sweep")


if __name__ == "__main__":
    main()
