"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N129 Multi-Corpus SSL Diversification.
Purpose: Deliver BSCCM_N129_multicorpus_ssl to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: min8 (CD19) & mean8 for N129 ConvNeXt-B/L models vs N137-A control, E14-wcls0, Plain-5, and Plain-5 + N129.
  - Panel b: Residual error correlation vs E14-wcls0 against pre-registered 0.85 keep and 0.88 kill thresholds.
  - Panel c: Per-marker Pearson r across all 8 single surface markers.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N129-ssl-corpus-diversification-member-convne"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(RES / "BSCCM_n129_scores.csv").set_index("arm")
    df_pm = pd.read_csv(RES / "BSCCM_n129_per_marker.csv")

    arms_a = [
        ("n137a_ens3", "Reg. ConvNeXt-B (BSCCM)", "ctrl"),
        ("n129b_reg_ens3", "4-microscope SSL (ConvNeXt-B)", "n129b"),
        ("n129l_reg_ens2", "4-microscope SSL (ConvNeXt-L)", "n129l"),
        ("E14-wcls0", "14-model baseline", "e14"),
        ("Plain-5", "5-model plain ens.", "p5"),
        ("Plain-5 + n129", "5-model plain + 4-mic. SSL", "p5n"),
    ]
    labels_a = [lbl for _, lbl, _ in arms_a]
    keys_a = [k for k, _, _ in arms_a]
    min8_vals = [float(df.loc[k, "min8"]) for k in keys_a]
    mean8_vals = [float(df.loc[k, "mean8"]) for k in keys_a]

    arms_b = [
        ("n137a_s0", "Reg. ConvNeXt-B (1s)"),
        ("n129b_plain_s0", "4-mic. SSL B plain"),
        ("n129b_reg_ens3", "4-mic. SSL B reg. (3s)"),
        ("n129l_plain_s0", "4-mic. SSL L plain"),
        ("n129l_reg_ens2", "4-mic. SSL L reg. (2s)"),
        ("n129_ens5_reg", "4-mic. SSL B+L (5s)"),
    ]
    resid_vals = [float(df.loc[k, "resid_E14"]) for k, _ in arms_b]
    resid_lbls = [lbl for _, lbl in arms_b]

    mk_order = ["CD16", "CD14", "CD3", "CD45", "CD123", "CD56", "HLA-DR", "CD19"]
    pv = df_pm.pivot(index="marker", columns="arm", values="r").loc[mk_order]

    pal = pfig.colors(
        ["Reg. ConvNeXt-B", "4-mic. SSL (ConvNeXt-B)", "4-mic. SSL (ConvNeXt-L)", "5-model plain + 4-mic. SSL", "5-model plain"],
        baseline=["Reg. ConvNeXt-B", "5-model plain"],
        primary="4-mic. SSL (ConvNeXt-B)",
        root=ROOT,
        persist=False,
    )
    c_ctrl, c_b, c_l, c_p5n, c_p5 = pal[0], pal[1], pal[2], pal[3], pal[4]

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=90, slide_mm="full", width_ratios=(1.1, 0.95, 1.25))

        x0 = np.arange(len(arms_a))
        w = 0.36
        ax0.bar(x0 - w / 2, min8_vals, width=w, color=c_b, edgecolor="black", linewidth=0.5 * pfig.K, label="Worst-marker r (CD19)")
        ax0.bar(x0 + w / 2, mean8_vals, width=w, color=c_l, edgecolor="black", linewidth=0.5 * pfig.K, label="Mean 8-marker r")
        ax0.axhline(0.411, linestyle="--", linewidth=0.8 * pfig.K, color="#444444", label="Improvement bar (0.411)")
        ax0.set(ylabel="Pearson r", ylim=(0.0, 0.88), xticks=x0)
        ax0.set_xticklabels(["Reg.\nConvNeXt-B", "4-mic. SSL\n(ConvNeXt-B)", "4-mic. SSL\n(ConvNeXt-L)", "14-model\nbaseline", "5-model\nplain", "5-m plain +\n4-mic. SSL"])
        for tk in ax0.get_xticklabels():
            tk.set(rotation=30, ha="right", rotation_mode="anchor")
        ax0.legend(loc="upper left", frameon=False, ncol=1)

        x1 = np.arange(len(arms_b))
        cols_b = [c_ctrl] + [c_b, c_b, c_l, c_l, c_p5n]
        ax1.bar(x1, resid_vals, width=0.58, color=cols_b, edgecolor="black", linewidth=0.5 * pfig.K)
        ax1.axhline(0.85, linestyle="--", linewidth=0.9 * pfig.K, color="#2b6cb0", label="Keep gate (<0.85)")
        ax1.axhline(0.88, linestyle=":", linewidth=0.9 * pfig.K, color="#c53030", label="Stop bar (>=0.88)")
        ax1.set(ylabel="Residual r vs 14-model baseline", ylim=(0.75, 1.02), xticks=x1)
        ax1.set_xticklabels([lbl for _, lbl in arms_b])
        for tk in ax1.get_xticklabels():
            tk.set(rotation=30, ha="right", rotation_mode="anchor")
        ax1.legend(loc="lower left", frameon=False)

        x2 = np.arange(len(mk_order))
        w2 = 0.25
        ax2.bar(x2 - w2, pv["n137a_ens3"], width=w2, color=c_ctrl, edgecolor="black", linewidth=0.45 * pfig.K, label="Reg. ConvNeXt-B")
        ax2.bar(x2, pv["n129_ens5_reg"], width=w2, color=c_b, edgecolor="black", linewidth=0.45 * pfig.K, label="4-mic. SSL (5s)")
        ax2.bar(x2 + w2, pv["Plain-5 + n129"], width=w2, color=c_p5n, edgecolor="black", linewidth=0.45 * pfig.K, label="5-m plain + 4-mic.")
        ax2.axhline(0.80, linestyle="--", linewidth=0.8 * pfig.K, color="#444444", label="r = 0.80 target")
        ax2.set(ylabel="Mean Pearson r (both test draws)", ylim=(0.0, 1.0), xticks=x2)
        ax2.set_xticklabels(mk_order)
        for tk in ax2.get_xticklabels():
            tk.set(rotation=30, ha="right", rotation_mode="anchor")
        ax2.legend(loc="upper right", frameon=False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N129_multicorpus_ssl"),
        venue="nature",
        fig_no="S2",
        source=[
            str((RES / "BSCCM_n129_scores.csv").relative_to(ROOT)),
            str((RES / "BSCCM_n129_per_marker.csv").relative_to(ROOT)),
        ],
        title="Multi-corpus SIGReg SSL across four label-free microscopes does not decorrelate single-model errors vs the 14-model baseline.",
        claim=(
            "Jointly pretraining ConvNeXt-B (200 epochs) and ConvNeXt-L (150 epochs) on BSCCM source-draw cells plus "
            "S-BIAD452, Cleanet A8, and S-BIAD505 label-free crops yields residual error correlations of 0.944-0.976 "
            "versus the 14-model baseline (failing the <0.85 decorrelation gate and exceeding the 0.88 stop bar), with mean single-model "
            "worst-marker r = 0.391 (ConvNeXt-B reg.) and 0.402 (ConvNeXt-L reg.), though adding 4-microscope SSL to the 5-model plain + Reg. ConvNeXt-B ensemble nudges "
            "worst-marker r to 0.4237."
        ),
        method=(
            "Per-corpus 3-channel patchify stems feed a shared ConvNeXt-B (200 epochs) or ConvNeXt-L (150 epochs) SIGReg "
            "trunk across BSCCM source-draw LED+phase cells and pure label-free crops from S-BIAD452, Cleanet A8, and "
            "S-BIAD505, strictly excluding held-out draw images. Fine-tuning uses plain or regularized ConvNeXt recipes with "
            "cell-class weight 0 on Test Draw 1."
        ),
        params={
            "encoders": "ConvNeXt-B 200 ep (3 seeds), ConvNeXt-L 150 ep (2 reg. + 1 plain seed)",
            "residual r vs 14-model baseline": "0.9443-0.9760 across all 4-microscope SSL models (gate <0.85, stop >=0.88)",
            "Worst-marker / Mean 8-marker r": "4-mic. SSL B (3s) 0.3981 / 0.6661; 4-mic. SSL L (2s) 0.4078 / 0.6602; 5-model plain + 4-mic. SSL 0.4227 / 0.6794",
            "highlight single metrics": "4-mic. SSL B plain CD123 0.6512; 4-mic. SSL L plain z-scored bal. acc. 0.6800",
        },
        panels={
            "a": {
                "legend": "Worst-marker Pearson r (CD19) and Mean 8-marker r for 4-microscope SSL ensembles versus Regularized ConvNeXt-B, 14-model baseline, 5-model plain ensemble, and combined ensemble.",
                "why": "Comparing standalone and ensemble correlations shows that multi-corpus SSL does not beat in-domain 400-epoch BSCCM encoders alone.",
            },
            "b": {
                "legend": "Residual error correlation relative to the 14-model baseline across 4-microscope SSL runs against pre-registered keep (<0.85) and stop (>=0.88) lines.",
                "why": "High residual correlation (0.944-0.976) demonstrates that fine-tuning on one BSCCM draw re-aligns errors to the same draw-specific signal.",
            },
            "c": {
                "legend": "Per-marker mean Pearson r (mean of Test Draw 0 and Test Draw 1) across all eight surface markers.",
                "why": "Marker profiles confirm uniform behavior across abundant and dim markers relative to BSCCM-only ensembles.",
            },
        },
        arrangement="Panel a summarises worst-marker and 8-marker correlations, panel b tests the residual-decorrelation gate, and panel c resolves all eight surface markers.",
    )
    print("DELIVERED:", OUT / "BSCCM_N129_multicorpus_ssl")


if __name__ == "__main__":
    main()
