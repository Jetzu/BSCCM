"""Origin: cc (Claude Code, 2026-12-13) - Uncensored 6-lineage confusion matrices across new BSCCM models.
Purpose: Deliver BSCCM_new_models_confusion_matrices to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ comparing
2x3 row-normalised (summed across b10 and b01 split-2 uncensored GMM gates, zero test-batch Z-scoring) confusion
matrices for:
  a) E14-wcls0 [reg] (legacy 14-member ensemble baseline)
  b) Plain-5 [reg] (plain multi-architecture ensemble)
  c) N137-A ens3 [reg] (regularized ConvNeXt-B400 baseline)
  d) N142-A ens3 [lin] (uncensored logit-adjusted multi-label lineage record)
  e) N144 ens3 [lin] (dual-zoom core-context + ResMLPHead)
  f) N143 ens3 [lin] (strict 3-fold source-OOF Plain-5 distillation)
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
CM_CSV = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_confusion.csv"
SC_CSV = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_scores.csv"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
LINEAGES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    df = pd.read_csv(CM_CSV)
    sc = pd.read_csv(SC_CSV).set_index("arm")

    panels = [
        ("E14-wcls0", "reg", "E14-wcls0", "E14-wcls0 [reg]"),
        ("Plain-5", "reg", "Plain-5", "Plain-5 [reg]"),
        ("n137a_ens3", "reg", "n137a_ens3", "N137-A ens3 [reg]"),
        ("n142a_ens3", "lin", "n142a_ens3 [lin]", "N142-A ens3 [lin]"),
        ("n144_ens3", "lin", "n144_ens3 [lin]", "N144 ens3 [lin]"),
        ("n143_ens3", "lin", "n143_ens3 [lin]", "N143 ens3 [lin]"),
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
        fig, axes = pfig.figure(2, 3, height_mm=138, slide_mm="full")
        axes_flat = axes.ravel()
        for k, (_, _, _, label) in enumerate(panels):
            ax = axes_flat[k]
            row_labels = LINEAGES if (k % 3 == 0) else [""] * 6
            col_labels = LINEAGES if (k >= 3) else [""] * 6
            cb = pfig.heatmap(
                ax,
                mats[label],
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
            ax.set_xlabel(f"{label} ({bals[label]:.1f}%)")
            if k % 3 == 0:
                ax.set_ylabel("True gated lineage")
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_new_models_confusion_matrices"),
        venue="nature",
        fig_no="12",
        source=[str(CM_CSV.relative_to(ROOT)), str(SC_CSV.relative_to(ROOT))],
        title="Uncensored logit-adjusted multi-label training raises calibrated six-lineage balanced accuracy without target-draw Z-scoring.",
        claim=(
            "Evaluated strictly without test-batch Z-scoring under floor-spike-filtered inductive GMM gates, the N142-A "
            "multi-label 3-seed ensemble raises 6-lineage raw balanced accuracy from 64.3% (N137-A) and 65.1% (E14-wcls0) "
            "to 67.5% (raising rare B-cell recall 34.4% -> 44.5% and Baso/pDC 39.4% -> 43.4%), while N144 dual-zoom "
            "ResMLP reaches 65.1% with record macro PR-AUC (0.6826)."
        ),
        method=(
            "Per-direction (b10, b01) confusion matrices on held-out split-2 cells are row-normalised to percentages over "
            "uncensored single-stain GMM valley positives (floor-clamp spike filter 0.15; MAD guard for non-CD16) and "
            "averaged across directions using raw uncalibrated argmax over six lineage outputs."
        ),
        params={
            "E14-wcls0 [reg]": f"bal_raw={bals['E14-wcls0 [reg]']:.1f}%",
            "Plain-5 / N137-A": f"bal_raw={bals['Plain-5 [reg]']:.1f}% / {bals['N137-A ens3 [reg]']:.1f}%",
            "N142-A ens3 [lin]": f"bal_raw={bals['N142-A ens3 [lin]']:.1f}% (B={mats['N142-A ens3 [lin]'][1,1]:.1f}%, NK={mats['N142-A ens3 [lin]'][2,2]:.1f}%, Baso={mats['N142-A ens3 [lin]'][5,5]:.1f}%)",
            "N144 / N143 [lin]": f"bal_raw={bals['N144 ens3 [lin]']:.1f}% / {bals['N143 ens3 [lin]']:.1f}%",
        },
        panels={
            "a": {"legend": "Uncensored 6-lineage confusion matrix for E14-wcls0 ensemble regression outputs (b10/b01 mean).", "why": "Establishes the legacy cross-draw ensemble baseline under raw argmax."},
            "b": {"legend": "Uncensored 6-lineage confusion matrix for Plain-5 plain ConvNeXt/ResNet ensemble.", "why": "Shows unregularized multi-architecture continuous regression baseline (66.4%)."},
            "c": {"legend": "Uncensored 6-lineage confusion matrix for 3-seed N137-A regularized ConvNeXt-B400 baseline.", "why": "Serves as exact backbone baseline before N142-A lineage calibration."},
            "d": {"legend": "Uncensored 6-lineage confusion matrix for 3-seed N142-A logit-adjusted multi-label lineage head.", "why": "Demonstrates balanced calibrated recall gains on B, NK, and Baso/pDC (67.5%)."},
            "e": {"legend": "Uncensored 6-lineage confusion matrix for 3-seed N144 dual-zoom core-context plus ResMLPHead.", "why": "Highlights B-cell PR-AUC gain alongside peripheral CD123/Baso trade-off."},
            "f": {"legend": "Uncensored 6-lineage confusion matrix for 3-seed N143 strict source-OOF Plain-5 distilled student.", "why": "Shows OOF distillation leaves T/Mono/Neutro intact while lowering Baso/pDC."},
        },
        arrangement="Top row (a-c) displays continuous-regression baselines; bottom row (d-f) compares calibrated N142-A, N144, and N143 lineage heads.",
    )
    print("DELIVERED:", OUT / "BSCCM_new_models_confusion_matrices")


if __name__ == "__main__":
    main()
