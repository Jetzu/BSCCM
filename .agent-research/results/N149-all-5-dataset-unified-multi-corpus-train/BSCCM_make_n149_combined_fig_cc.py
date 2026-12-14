"""Origin: cc (Claude Code, 2026-12-13) - Multi-dataset held-out validation summary figure.
Purpose: Deliver BSCCM_N149_all_datasets_combined to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Held-out unseen donor/split generalization across 4 external label-free cohorts comparing
    Single-Dataset Baselines vs Unified 5-Dataset Generalist.
  - Panel b: BSCCM cross-draw performance across BSCCM-only 3-ConvNeXt calibrated ensemble, Unified 5-Dataset
    Generalist, 5-Dataset -> BSCCM Adapted ensemble, and Combined Adapted + BSCCM Ensemble.
  - Panel c: Signed change from Single-Dataset Baselines across all five held-out cohorts.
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

BS_CSV = RES / "BSCCM_n149_bsccm_scores.csv"
EXT_CSV = RES / "BSCCM_n149_ext_summary.csv"


def main():
    bs = pd.read_csv(BS_CSV).set_index("arm")
    ext = pd.read_csv(EXT_CSV)

    def _ext_val(ds_prefix: str, model_lbl: str, col: str) -> float:
        sub = ext[ext["dataset"].str.startswith(ds_prefix) & (ext["model"] == model_lbl)]
        assert len(sub) == 1, f"Missing {ds_prefix} / {model_lbl}"
        return float(sub[col].iloc[0])

    ext_specs = [
        ("S-BIAD452 (r)", "S-BIAD452 (markers", "primary_val"),
        ("S-BIAD452 (5-lin.)", "S-BIAD452 (5-lineage", "primary_val"),
        ("Cleanet A8 (r)", "Cleanet A8", "primary_val"),
        ("BBBC045 (4-lin.)", "BBBC045", "primary_val"),
        ("RT-DC (6-lin.)", "Guck RT-DC", "primary_val"),
        ("RT-DC (PR-AUC)", "Guck RT-DC", "secondary_val"),
    ]
    ext_lbls = [s[0] for s in ext_specs]
    v_single = [_ext_val(p, "Single-Dataset Baseline", c) for _, p, c in ext_specs]
    v_unified = [_ext_val(p, "Unified 5-Dataset (All 8 Ens.)", c) for _, p, c in ext_specs]

    # BSCCM arms
    bs_arms = [
        ("N148-ConvNeXt3 [lin]", "BSCCM-only 3-ConvNeXt"),
        ("N149-S1-Blend [lin]", "Unified 5-Dataset"),
        ("N149-S2-Blend [lin]", "5-DS -> BSCCM Adapted"),
        ("N149-S2 + N148 [lin]", "Adapted + BSCCM Ens."),
    ]
    bs_lbls = [lbl for _, lbl in bs_arms]
    bs_min8 = [float(bs.loc[k, "min8"]) for k, _ in bs_arms]
    bs_mean8 = [float(bs.loc[k, "mean8"]) for k, _ in bs_arms]
    bs_bal = [float(bs.loc[k, "bal_raw"]) for k, _ in bs_arms]
    bs_pr = [float(bs.loc[k, "macro_prauc"]) for k, _ in bs_arms]

    # Panel c: signed gains across all 5 datasets (percentage/r-x100 points)
    delta_items = [
        ("Cleanet (7-marker r)", 100.0 * (v_unified[2] - v_single[2])),
        ("RT-DC (PR-AUC)", 100.0 * (v_unified[5] - v_single[5])),
        ("RT-DC (6-lin. acc.)", 100.0 * (v_unified[4] - v_single[4])),
        ("BBBC045 (4-lin. acc.)", 100.0 * (v_unified[3] - v_single[3])),
        ("S-BIAD452 (9-marker r)", 100.0 * (v_unified[0] - v_single[0])),
        ("S-BIAD452 (5-lin. acc.)", 100.0 * (v_unified[1] - v_single[1])),
        ("BSCCM Ens. (PR-AUC)", 100.0 * (bs_pr[3] - bs_pr[0])),
        ("BSCCM Ens. (bal. acc.)", 100.0 * (bs_bal[3] - bs_bal[0])),
        ("BSCCM Ens. (worst r)", 100.0 * (bs_min8[3] - bs_min8[0])),
    ]
    d_names = [d[0] for d in delta_items]
    d_vals = np.array([d[1] for d in delta_items], dtype=float)

    pal_a = pfig.colors(
        ["Single-Dataset Baseline", "Unified 5-Dataset Generalist"],
        baseline=["Single-Dataset Baseline"],
        primary="Unified 5-Dataset Generalist",
        root=ROOT,
        persist=False,
    )
    pal_b = pfig.colors(
        ["Worst-marker r (CD19)", "Mean 8-marker r", "6-lin. bal. acc.", "Macro PR-AUC"],
        baseline=["Worst-marker r (CD19)"],
        primary="6-lin. bal. acc.",
        root=ROOT,
        persist=False,
    )
    cmap_div = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=98, slide_mm="full", width_ratios=(1.1, 1.05, 0.95))

        x0 = np.arange(len(ext_lbls))
        w0 = 0.36
        ax0.bar(x0 - w0 / 2, v_single, width=w0, color=pal_a[0], edgecolor="black", linewidth=0.5 * pfig.K, label="Single-Dataset Baseline")
        ax0.bar(x0 + w0 / 2, v_unified, width=w0, color=pal_a[1], edgecolor="black", linewidth=0.5 * pfig.K, label="Unified 5-Dataset Gen.")
        ax0.set(ylabel="Held-out donor/split score", ylim=(0.35, 1.04), xticks=x0)
        ax0.set_xticklabels(ext_lbls, rotation=28, ha="right")
        ax0.legend(loc="upper left", frameon=False)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        x1 = np.arange(len(bs_lbls))
        w1 = 0.20
        ax1.bar(x1 - 1.5 * w1, bs_min8, width=w1, color=pal_b[0], edgecolor="black", linewidth=0.45 * pfig.K, label="Worst-marker r")
        ax1.bar(x1 - 0.5 * w1, bs_mean8, width=w1, color=pal_b[1], edgecolor="black", linewidth=0.45 * pfig.K, label="Mean 8-marker r")
        ax1.bar(x1 + 0.5 * w1, bs_bal, width=w1, color=pal_b[2], edgecolor="black", linewidth=0.45 * pfig.K, label="6-lin. bal. acc.")
        ax1.bar(x1 + 1.5 * w1, bs_pr, width=w1, color=pal_b[3], edgecolor="black", linewidth=0.45 * pfig.K, label="Macro PR-AUC")
        ax1.set(ylabel="BSCCM cross-draw score", ylim=(0.32, 0.78), xticks=x1)
        ax1.set_xticklabels(bs_lbls, rotation=26, ha="right")
        ax1.legend(loc="upper right", frameon=False, ncol=2)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        y2 = np.arange(len(d_names))
        bcols = [cmap_div(0.82) if d >= 0 else cmap_div(0.18) for d in d_vals]
        ax2.barh(y2, d_vals, color=bcols, edgecolor="black", linewidth=0.5 * pfig.K, height=0.60)
        ax2.axvline(0.0, color="black", linewidth=0.8)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(d_names)
        ax2.invert_yaxis()
        lim_lo = min(-9.5, float(d_vals.min()) - 1.5)
        lim_hi = max(7.0, float(d_vals.max()) + 1.5)
        ax2.set(xlabel="Shift vs single DS (pp / .01 r)", xlim=(lim_lo, lim_hi))
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N149_all_datasets_combined"),
        venue="nature",
        fig_no="20",
        source=[str(BS_CSV.relative_to(ROOT)), str(EXT_CSV.relative_to(ROOT))],
        title="Combining five label-free white blood cell datasets lifts unseen-donor generalization across three external cohorts and enables two-stage target adaptation.",
        claim=(
            f"Joint training across five imaging instruments with strict per-dataset held-out validation splits outperforms matched "
            f"single-dataset models on 3 of 4 external cohorts—Cleanet A8 ({v_unified[2]:.3f} vs {v_single[2]:.3f} 7-marker r), "
            f"BBBC045 ({100*v_unified[3]:.2f}% vs {100*v_single[3]:.2f}% 4-lineage accuracy), and RT-DC ({100*v_unified[4]:.1f}% "
            f"vs {100*v_single[4]:.1f}% 6-lineage accuracy; PR-AUC {v_unified[5]:.3f} vs {v_single[5]:.3f})—while two-stage adaptation "
            f"restores BSCCM cross-draw alignment ({bs_min8[2]:.4f} worst-marker r, {100*bs_bal[2]:.1f}% balanced accuracy) and "
            f"combined ensembling yields {bs_min8[3]:.4f} worst-marker r, {100*bs_bal[3]:.1f}% balanced accuracy, and {bs_pr[3]:.4f} macro PR-AUC."
        ),
        method=(
            "Five label-free WBC corpora (BSCCM LED-array cross-draw, S-BIAD452 ImageStream Donors 1-2 train / Donor 3 val, "
            "Cleanet BD A8 6 donors train / Healthy BM 2 val, BBBC045 ImageStream 11 donors train / 2 donors val, and RT-DC train / test split) "
            "share a 4-microscope SSL-pretrained ConvNeXt trunk through dataset-specific 3-channel stems and FiLM adapters, "
            "followed by cosine annealing and 5-epoch BSCCM target adaptation."
        ),
        params={
            "Cleanet 7-marker r": f"Unified {v_unified[2]:.4f} vs Single {v_single[2]:.4f}",
            "BBBC045 4-lin. acc.": f"Unified {100*v_unified[3]:.2f}% vs Single {100*v_single[3]:.2f}%",
            "Guck RT-DC 6-lin.": f"Unified {100*v_unified[4]:.2f}% (PR-AUC {v_unified[5]:.4f}) vs Single {100*v_single[4]:.2f}% (PR-AUC {v_single[5]:.4f})",
            "S-BIAD452 sample2": f"Unified r={v_unified[0]:.4f}, acc={100*v_unified[1]:.1f}% vs Single r={v_single[0]:.4f}, acc={100*v_single[1]:.1f}%",
            "BSCCM Stage 1 / Adapted / Combined": f"Worst r: {bs_min8[1]:.4f} / {bs_min8[2]:.4f} / {bs_min8[3]:.4f}; PR-AUC: {bs_pr[1]:.4f} / {bs_pr[2]:.4f} / {bs_pr[3]:.4f}",
        },
        panels={
            "a": {"legend": "Held-out unseen-donor / test-split comparison across S-BIAD452, Cleanet A8, BBBC045, and RT-DC between matched single-dataset ConvNeXt-B baselines (grey) and the Unified 5-Dataset Generalist (blue).", "why": "Tests whether multi-instrument pooling beats single-cohort training on external held-out cohorts."},
            "b": {"legend": "BSCCM cross-draw alignment and 6-lineage classification comparing BSCCM-only 3-ConvNeXt calibrated ensemble, Unified 5-Dataset Generalist, Stage-2 BSCCM-Adapted model, and Adapted + BSCCM ensemble.", "why": "Quantifies generalist-to-BSCCM trade-off and Stage-2 target adaptation recovery."},
            "c": {"legend": "Signed difference vs single-corpus baselines across all five held-out cohorts (blue positive, red negative).", "why": "Summarizes gains and cross-instrument trade-offs on one common scale."},
        },
        arrangement="Panel a benchmarks four external held-out validation sets, panel b tracks BSCCM Stage 1 -> Stage 2 adaptation, and panel c shows signed gains across all five cohorts.",
    )
    print("DELIVERED:", OUT / "BSCCM_N149_all_datasets_combined")


if __name__ == "__main__":
    main()
