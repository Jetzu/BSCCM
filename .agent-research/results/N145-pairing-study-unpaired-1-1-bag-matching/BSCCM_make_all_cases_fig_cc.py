"""Origin: cc (Claude Code, 2026-12-13) - Complete 3x5 master confusion-matrix figure covering ALL 15 pairing cases.
Purpose: Deliver BSCCM_all_pairing_cases_summary to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panels a-h: All 8 BSCCM 6x6 lineage confusion matrices (Paired 1-cell, Unpaired Bag 4, FOV ~8,
    Bag 16, Bag 64, Bag 256, Whole slide ~26k, Disjoint halves not 1:1).
  - Panels i-o: All 7 S-BIAD452 LODO 5x5 lineage confusion matrices (Paired 1:1, Constant mix K=1,
    Varied K=4, K=16, K=64, K=16 + 1% paired, K=16 + 5% paired).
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

BSCCM_SC = RES / "BSCCM_n145_bsccm_scores.csv"
BSCCM_CM = RES / "BSCCM_n145_bsccm_confusion.csv"
B2_SC = RES / "BSCCM_n145_b2_summary.csv"
B2_CM = RES / "BSCCM_n145_b2_cm5.csv"

LIN6 = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
LIN5 = ["T", "B", "NK", "Mono", "Neutro"]


def _load_cm(df, arm, lin_order, val_col, tcol, pcol):
    sub = df[df["arm"] == arm]
    M = np.zeros((len(lin_order), len(lin_order)), dtype=float)
    for i, t in enumerate(lin_order):
        for j, p in enumerate(lin_order):
            v = sub[(sub[tcol] == t) & (sub[pcol] == p)][val_col]
            M[i, j] = float(v.iloc[0]) if len(v) else np.nan
    return M


def main():
    sc_a = pd.read_csv(BSCCM_SC).set_index("arm")
    cm_a = pd.read_csv(BSCCM_CM)
    cm_a = cm_a[cm_a["split"] == "summed"].copy()
    sc_b = pd.read_csv(B2_SC).set_index("arm")
    cm_b = pd.read_csv(B2_CM)

    all_cases = [
        ("BSCCM", "bag1", "BSCCM: Paired", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bag4", "BSCCM: Bag 4", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bagfov", "BSCCM: FOV ~8", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bag16", "BSCCM: Bag 16", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bag64", "BSCCM: Bag 64", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bag256", "BSCCM: Bag 256", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "bagslide", "BSCCM: Slide", LIN6, "row_pct", "truth", "predicted"),
        ("BSCCM", "b1disjoint", "BSCCM: Disjoint", LIN6, "row_pct", "truth", "predicted"),
        ("SBIAD", "paired", "S-BIAD: Paired", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k1", "S-BIAD: Const. K=1", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k4", "S-BIAD: K=4", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k16", "S-BIAD: K=16", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k64", "S-BIAD: K=64", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k16_a1", "S-BIAD: K=16+1%", LIN5, "row_pct", "true", "pred"),
        ("SBIAD", "k16_a5", "S-BIAD: K=16+5%", LIN5, "row_pct", "true", "pred"),
    ]

    mats, scores = [], []
    for ds, arm, _, lins, vcol, tcol, pcol in all_cases:
        mats.append(_load_cm(cm_a if ds == "BSCCM" else cm_b, arm, lins, vcol, tcol, pcol))
        scores.append(100.0 * float(sc_a.loc[arm, "helma_rec_sum"] if ds == "BSCCM" else sc_b.loc[arm, "bal_acc5"]))

    cmap_seq = pfig.cmap("house", kind="seq")

    def build():
        fig, axes = pfig.figure(3, 5, height_mm=164, slide_mm="full")
        axes_flat = axes.ravel()
        for idx, (ds, arm, lbl, lins, _, _, _) in enumerate(all_cases):
            ax = axes_flat[idx]
            r, c = divmod(idx, 5)
            row_lbls = lins if (c == 0 or idx == 8) else [""] * len(lins)
            col_lbls = lins if (r == 2 or idx in (3, 4)) else [""] * len(lins)
            cb = pfig.heatmap(
                ax, mats[idx], row_lbls, col_lbls,
                cmap=cmap_seq, vmin=0.0, vmax=100.0,
                label="Row %" if c == 4 else None,
                values="{:.0f}",
            )
            if c != 4 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{lbl}\n({scores[idx]:.1f}%)")
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if col_lbls[0]:
                ax.tick_params(axis="x", labelrotation=32)
        return fig

    panels_meta = {}
    for lt, (ds, _, lbl, _, _, _, _), scv in zip("abcdefghijklmno", all_cases, scores, strict=True):
        panels_meta[lt] = {
            "legend": f"Row-normalised confusion matrix for {lbl} ({scv:.1f}% balanced accuracy/recall).",
            "why": f"Displays complete class-level prediction distribution for {lbl}.",
        }

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_all_pairing_cases_summary"),
        venue="nature",
        fig_no="17",
        source=[str(BSCCM_SC.relative_to(ROOT)), str(BSCCM_CM.relative_to(ROOT)), str(B2_SC.relative_to(ROOT)), str(B2_CM.relative_to(ROOT))],
        title="Complete lineage confusion matrices across all 15 pairing regimes spanning BSCCM and unseen-donor S-BIAD452.",
        claim=(
            f"Showing all 15 tested pairing cases side by side: on BSCCM, 6-lineage diagonal structure persists from Paired "
            f"({scores[0]:.1f}%) through Bag 4 ({scores[1]:.1f}%), FOV ~8 ({scores[2]:.1f}%), and Bag 16 ({scores[3]:.1f}%) "
            f"before washing out at Bag 64 ({scores[4]:.1f}%), Bag 256 ({scores[5]:.1f}%), Whole slide ({scores[6]:.1f}%), "
            f"and Not-1:1 constant disjoint halves ({scores[7]:.1f}%); on S-BIAD452 unseen donors, constant-mix K=1 collapses "
            f"({scores[9]:.1f}% vs {scores[8]:.1f}% Paired), pure composition shifts restore diagonal structure across K=4 ({scores[10]:.1f}%), "
            f"K=16 ({scores[11]:.1f}%), and K=64 ({scores[12]:.1f}%), and 1%-5% paired anchors recover {scores[13]:.1f}%-{scores[14]:.1f}% balanced accuracy."
        ),
        method=(
            "Panels a-h display all eight BSCCM single-stain cross-draw ConvNeXt-B regimes evaluated on split-2 held-out cells "
            "(6 lineages, summed across Test Draw 0 and Test Draw 1). Panels i-o display all seven S-BIAD452 leave-one-donor-out "
            "ConvNeXt-B regimes summed across three held-out donors (5 lineages, source-frozen GMM gates)."
        ),
        params={
            "BSCCM 8 cases recall": ", ".join(f"{lbl}={scores[i]:.1f}%" for i, (_, _, lbl, _, _, _, _) in enumerate(all_cases[:8])),
            "S-BIAD452 7 cases acc.": ", ".join(f"{lbl}={scores[i+8]:.1f}%" for i, (_, _, lbl, _, _, _, _) in enumerate(all_cases[8:])),
        },
        panels=panels_meta,
        arrangement="Panels a-h show all eight BSCCM 6-lineage regimes; panels i-o show all seven S-BIAD452 5-lineage regimes.",
    )
    print("DELIVERED:", OUT / "BSCCM_all_pairing_cases_summary")


if __name__ == "__main__":
    main()
