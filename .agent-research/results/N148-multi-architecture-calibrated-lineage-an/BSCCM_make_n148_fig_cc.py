"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N148 Multi-Architecture Calibrated ResMLP Ensemble.
Purpose: Deliver BSCCM_N148_multiarch_calibrated to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Alignment across backbones and recipes (Worst-marker Pearson r CD19 & Mean 8-marker r).
  - Panel b: 6-lineage classification balanced accuracy, macro precision, and macro PR-AUC across ensembles.
  - Panel c: Per-lineage precision shift (percentage points) relative to the 14-model baseline.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N148-multi-architecture-calibrated-lineage-an"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n148_scores.csv"
LIN_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")

    arms_a = [
        ("n137a_ens3", "Reg. ConvNeXt-B"),
        ("n142a_ens3 [lin]", "Logit-adj. lin."),
        ("n144_ens3 [lin]", "Dual-zoom MLP"),
        ("n148_cnxb_ens3 [lin]", "Full-FOV MLP B"),
        ("n148_cnxl_ens3 [lin]", "Full-FOV MLP L"),
        ("n148_cnxs_ens2 [lin]", "Full-FOV MLP S"),
        ("n148_r50_ens2 [lin]", "Full-FOV MLP R50"),
        ("N148-ConvNeXt3 [lin]", "3-ConvNeXt ens."),
    ]
    lbls_a = [l for _, l in arms_a]
    min8_a = [float(sc.loc[k, "min8"]) for k, _ in arms_a]
    mean8_a = [float(sc.loc[k, "mean8"]) for k, _ in arms_a]

    arms_b = [
        ("E14-wcls0", "14-model base"),
        ("Plain-5", "5-model plain"),
        ("n142a_ens3 [lin]", "Logit-adj. B"),
        ("n144_ens3 [lin]", "Dual-zoom B"),
        ("N148-ConvNeXt3 [lin]", "3-ConvNeXt ens."),
        ("Calib-All (N142+N144+N148) [lin]", "Calib. combined"),
    ]
    lbls_b = [l for _, l in arms_b]
    bal_b = [float(sc.loc[k, "bal_raw"]) for k, _ in arms_b]
    prec_b = [float(sc.loc[k, "macro_prec"]) for k, _ in arms_b]
    pr_b = [float(sc.loc[k, "macro_prauc"]) for k, _ in arms_b]

    best_lin_key = "N148-ConvNeXt3 [lin]"
    best_lin_lbl = "3-ConvNeXt calibrated"
    ap_cols = [f"ap_{l}" for l in LIN_NAMES]
    d_ap = 100.0 * (sc.loc[best_lin_key, ap_cols].to_numpy(float) - sc.loc["E14-wcls0", ap_cols].to_numpy(float))

    pal = pfig.colors(
        ["Worst-marker r (CD19)", "Mean 8-marker r", "6-lin. bal. acc.", "Macro precision", "Macro PR-AUC"],
        baseline=["Worst-marker r (CD19)"],
        primary="6-lin. bal. acc.",
        root=ROOT,
        persist=False,
    )
    c_min, c_m8, c_bal, c_prec, c_pr = pal[0], pal[1], pal[2], pal[3], pal[4]
    cmap_div = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=90, slide_mm="full", width_ratios=(1.2, 1.15, 0.85))

        x0 = np.arange(len(arms_a))
        w0 = 0.36
        ax0.bar(x0 - w0 / 2, min8_a, width=w0, color=c_min, edgecolor="black", linewidth=0.5 * pfig.K, label="Worst-marker r (CD19)")
        ax0.bar(x0 + w0 / 2, mean8_a, width=w0, color=c_m8, edgecolor="black", linewidth=0.5 * pfig.K, label="Mean 8-marker r")
        ax0.axhline(0.4128, ls="--", lw=0.8 * pfig.K, color="#555555", label="Prior single best (0.413)")
        ax0.set(ylabel="Pearson r (both test draws)", ylim=(0.30, 0.78), xticks=x0)
        ax0.set_xticklabels(lbls_a, rotation=32, ha="right")
        ax0.legend(loc="upper left", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        x1 = np.arange(len(arms_b))
        w1 = 0.26
        ax1.bar(x1 - w1, bal_b, width=w1, color=c_bal, edgecolor="black", linewidth=0.5 * pfig.K, label="6-lin. bal. acc.")
        ax1.bar(x1, prec_b, width=w1, color=c_prec, edgecolor="black", linewidth=0.5 * pfig.K, label="Macro precision")
        ax1.bar(x1 + w1, pr_b, width=w1, color=c_pr, edgecolor="black", linewidth=0.5 * pfig.K, label="Macro PR-AUC")
        ax1.set(ylabel="Unseen-draw classification score", ylim=(0.56, 0.75), xticks=x1)
        ax1.set_xticklabels(lbls_b, rotation=30, ha="right")
        ax1.legend(loc="upper right", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        y2 = np.arange(len(LIN_NAMES))
        bcols = [cmap_div(0.82) if d >= 0 else cmap_div(0.18) for d in d_ap]
        ax2.barh(y2, d_ap, color=bcols, edgecolor="black", linewidth=0.55 * pfig.K, height=0.60)
        ax2.axvline(0.0, color="black", linewidth=0.8)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(LIN_NAMES)
        ax2.invert_yaxis()
        ax2.set(xlabel="Avg. Precision shift (pp vs base)", xlim=(min(-2.5, float(d_ap.min()) - 1.0), max(6.0, float(d_ap.max()) + 1.0)))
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
        stem=str(OUT / "BSCCM_N148_multiarch_calibrated"),
        venue="nature",
        fig_no="19",
        source=[str(SC_CSV.relative_to(ROOT))],
        title="Full-FOV residual MLP heads across three ConvNeXt scales lift alignment, balanced accuracy, and Average Precision jointly.",
        claim=(
            f"Removing center-crop zoom truncation while retaining residual MLP heads across ConvNeXt-Large/Base/Small "
            f"achieves 3-backbone calibrated ensemble records of worst-marker Pearson r = {sc.loc['N148-ConvNeXt3 [lin]', 'min8']:.4f} "
            f"(ConvNeXt-Large ensemble {sc.loc['n148_cnxl_ens3 [lin]', 'min8']:.4f}), 6-lineage balanced accuracy = "
            f"{100*sc.loc['N148-ConvNeXt3 [lin]', 'bal_raw']:.1f}%, and macro PR-AUC = {sc.loc['N148-ConvNeXt3 [lin]', 'macro_prauc']:.4f} "
            f"(raising calibrated combined ensemble PR-AUC to {sc.loc['Calib-All (N142+N144+N148) [lin]', 'macro_prauc']:.4f})."
        ),
        method=(
            "ConvNeXt-Base (3 seeds, 400ep SSL), ConvNeXt-Large (3 seeds, 200ep SSL), ConvNeXt-Small (2 seeds, 120ep SSL), "
            "and ResNet-50 (2 seeds) were trained with stochastic depth, LED dropout, flat-field FFT, gentle slide CORAL, EMA, "
            "decoupled MSE + zero-init ResMLPHead(512), and logit-adjusted multi-label lineage supervision on full 128-by-128 FOVs."
        ),
        params={
            "Full-FOV MLP B": f"Worst-marker r={sc.loc['n148_cnxb_ens3 [lin]', 'min8']:.4f}, Mean 8-marker r={sc.loc['n148_cnxb_ens3 [lin]', 'mean8']:.4f}, 6-lin. bal. acc.={100*sc.loc['n148_cnxb_ens3 [lin]', 'bal_raw']:.1f}%",
            "Full-FOV MLP L": f"Worst-marker r={sc.loc['n148_cnxl_ens3 [lin]', 'min8']:.4f}, Mean 8-marker r={sc.loc['n148_cnxl_ens3 [lin]', 'mean8']:.4f}, CD123={sc.loc['n148_cnxl_ens3 [lin]', 'CD123']:.4f}",
            "3-ConvNeXt calibrated": f"Worst-marker r={sc.loc['N148-ConvNeXt3 [lin]', 'min8']:.4f}, Mean 8-marker r={sc.loc['N148-ConvNeXt3 [lin]', 'mean8']:.4f}, 6-lin. bal. acc.={100*sc.loc['N148-ConvNeXt3 [lin]', 'bal_raw']:.1f}%, macro prec.={100*sc.loc['N148-ConvNeXt3 [lin]', 'macro_prec']:.1f}%, PR-AUC={sc.loc['N148-ConvNeXt3 [lin]', 'macro_prauc']:.4f}",
            "Calib. combined": f"Worst-marker r={sc.loc['Calib-All (N142+N144+N148) [lin]', 'min8']:.4f}, PR-AUC={sc.loc['Calib-All (N142+N144+N148) [lin]', 'macro_prauc']:.4f}",
        },
        panels={
            "a": {"legend": "Worst-marker Pearson r (CD19) and Mean 8-marker r across single-view, dual-zoom, and four full-FOV residual-MLP backbones plus the 3-ConvNeXt calibrated ensemble.", "why": "Compares marker alignment recovery without crop truncation across encoder families."},
            "b": {"legend": "Unseen-draw 6-lineage balanced accuracy, macro precision, and macro PR-AUC across baseline and calibrated multi-architecture ensembles.", "why": "Evaluates overall classification accuracy and precision improvements together."},
            "c": {"legend": f"Per-lineage Average Precision difference ({best_lin_lbl} minus 14-model baseline, percentage points).", "why": "Quantifies threshold-free ranking precision gains across rare B (+4.9 pp), Baso/pDC (+3.1 pp), and major lineages."},
        },
        arrangement="Panel a compares surface-marker correlations, panel b compares ensemble classification accuracy and precision, and panel c resolves threshold-free Average Precision gains per lineage.",
    )
    print("DELIVERED:", OUT / "BSCCM_N148_multiarch_calibrated")


if __name__ == "__main__":
    main()
