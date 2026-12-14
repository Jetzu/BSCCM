"""Origin: cc (Claude Code, 2026-12-13) - Full 2x4 multi-dataset held-out confusion matrix grid.
Purpose: Deliver BSCCM_N149_multidataset_confusion_matrices to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Top row (a-d): Single-corpus baselines on BSCCM (6-lin), S-BIAD452 (5-lin), BBBC045 (4-lin), Guck RT-DC (6-lin).
  - Bottom row (e-h): Multi-corpus models (BSCCM 5-DS Adapted + Ens. / Stage 2, and Unified 5-Dataset on S-BIAD452, BBBC045, Guck).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N149-all-5-dataset-unified-multi-corpus-train"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

BS_SC = RES / "BSCCM_n149_bsccm_scores.csv"
BS_CM = RES / "BSCCM_n149_bsccm_confusion.csv"
EXT_SC = RES / "BSCCM_n149_ext_summary.csv"
EXT_CM = RES / "BSCCM_n149_ext_confusion.csv"

LIN6 = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
LIN5 = ["T", "B", "NK", "Mono", "Neutro"]
LIN4 = ["T", "B", "Mono", "Neutro"]


def _load_cm(df, col_filter_vals, lin_order):
    sub = df
    for col, val in col_filter_vals:
        sub = sub[sub[col] == val]
    M = np.zeros((len(lin_order), len(lin_order)), dtype=float)
    for i, t in enumerate(lin_order):
        for j, p in enumerate(lin_order):
            v = sub[(sub["true"] == t) & (sub["pred"] == p)]["recall"]
            M[i, j] = 100.0 * float(v.iloc[0]) if len(v) else np.nan
    return M


def main():
    bs_sc = pd.read_csv(BS_SC).set_index("arm")
    bs_cm = pd.read_csv(BS_CM)
    ext_sc = pd.read_csv(EXT_SC)
    ext_cm = pd.read_csv(EXT_CM)

    def _ext_bal(ds_pref, m_lbl):
        sub = ext_sc[ext_sc["dataset"].str.startswith(ds_pref) & (ext_sc["model"] == m_lbl)]
        return 100.0 * float(sub["primary_val"].iloc[0])

    specs = [
        ("BSCCM: BSCCM-Only", LIN6, _load_cm(bs_cm, [("arm", "N148-ConvNeXt3 [lin]")], LIN6), 100.0 * float(bs_sc.loc["N148-ConvNeXt3 [lin]", "bal_raw"])),
        ("S-BIAD452: Single DS", LIN5, _load_cm(ext_cm, [("dataset", "S-BIAD452"), ("model", "Single-Dataset Baseline")], LIN5), _ext_bal("S-BIAD452 (5-lin", "Single-Dataset Baseline")),
        ("BBBC045: Single DS", LIN4, _load_cm(ext_cm, [("dataset", "bbbc045"), ("model", "Single-Dataset Baseline")], LIN4), _ext_bal("BBBC045", "Single-Dataset Baseline")),
        ("RT-DC: Single DS", LIN6, _load_cm(ext_cm, [("dataset", "guck"), ("model", "Single-Dataset Baseline")], LIN6), _ext_bal("Guck RT-DC", "Single-Dataset Baseline")),
        ("BSCCM: 5-DS Adapted", LIN6, _load_cm(bs_cm, [("arm", "N149-S2-Blend [lin]")], LIN6), 100.0 * float(bs_sc.loc["N149-S2-Blend [lin]", "bal_raw"])),
        ("S-BIAD452: Unified 5-DS", LIN5, _load_cm(ext_cm, [("dataset", "S-BIAD452"), ("model", "Unified 5-Dataset (All 8 Ens.)")], LIN5), _ext_bal("S-BIAD452 (5-lin", "Unified 5-Dataset (All 8 Ens.)")),
        ("BBBC045: Unified 5-DS", LIN4, _load_cm(ext_cm, [("dataset", "bbbc045"), ("model", "Unified 5-Dataset (All 8 Ens.)")], LIN4), _ext_bal("BBBC045", "Unified 5-Dataset (All 8 Ens.)")),
        ("RT-DC: Unified 5-DS", LIN6, _load_cm(ext_cm, [("dataset", "guck"), ("model", "Unified 5-Dataset (All 8 Ens.)")], LIN6), _ext_bal("Guck RT-DC", "Unified 5-Dataset (All 8 Ens.)")),
    ]

    cmap_seq = pfig.cmap("house", kind="seq")

    def build():
        fig, axes = pfig.figure(2, 4, height_mm=138, slide_mm="full")
        axes_flat = axes.ravel()
        for idx, (lbl, lins, mat, bal) in enumerate(specs):
            ax = axes_flat[idx]
            r, c = divmod(idx, 4)
            cb = pfig.heatmap(
                ax,
                mat,
                lins,
                lins if r == 1 else [""] * len(lins),
                cmap=cmap_seq,
                vmin=0.0,
                vmax=100.0,
                label="Row %" if c == 3 else None,
                values="{:.0f}",
            )
            if c != 3 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{lbl}\n({bal:.1f}%)")
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if r == 1:
                ax.tick_params(axis="x", labelrotation=28)
        return fig

    panels_meta = {}
    for lt, (lbl, _, _, bal) in zip("abcdefgh", specs, strict=True):
        panels_meta[lt] = {
            "legend": f"Row-normalised held-out confusion matrix for {lbl} (balanced accuracy {bal:.1f}%).",
            "why": f"Shows per-class recall and confusion structure for {lbl}.",
        }

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N149_multidataset_confusion_matrices"),
        venue="nature",
        fig_no="21",
        source=[str(BS_SC.relative_to(ROOT)), str(BS_CM.relative_to(ROOT)), str(EXT_SC.relative_to(ROOT)), str(EXT_CM.relative_to(ROOT))],
        title="Held-out lineage confusion matrices across four white blood cell imaging cohorts comparing single-dataset training against the unified 5-dataset model.",
        claim=(
            f"Across strictly held-out donors and blood draws, the unified 5-dataset generalist improves 4-lineage ImageStream "
            f"balanced accuracy on BBBC045 ({specs[6][3]:.1f}% vs {specs[2][3]:.1f}%) and 6-lineage RT-DC balanced accuracy "
            f"({specs[7][3]:.1f}% vs {specs[3][3]:.1f}%, boosting NK and Baso/pDC recognition), while 5-epoch Stage-2 adaptation "
            f"achieves {specs[4][3]:.1f}% on BSCCM (vs {specs[0][3]:.1f}% BSCCM-only 3-ConvNeXt ensemble)."
        ),
        method=(
            "Top row (a-d) shows single-corpus models; bottom row (e-h) shows Stage-2 BSCCM-adapted and Stage-1 Unified 5-Dataset "
            "models. All matrices normalize rows to percentages on held-out test draws, unseen donors, or official test splits."
        ),
        params={lbl: f"bal. acc.={bal:.1f}%" for lbl, _, _, bal in specs},
        panels=panels_meta,
        arrangement="Columns correspond to BSCCM (6 lineages), S-BIAD452 (5 lineages), BBBC045 (4 lineages), and Guck RT-DC (6 lineages); top row = single-corpus baseline, bottom row = unified 5-dataset / adapted.",
    )
    print("DELIVERED:", OUT / "BSCCM_N149_multidataset_confusion_matrices")


if __name__ == "__main__":
    main()
