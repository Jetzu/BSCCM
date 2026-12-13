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
        ("n137a_ens3", "N137-A ens3 (BSCCM)", "ctrl"),
        ("n129b_reg_ens3", "N129-B ens3 (Multi-corpus)", "n129b"),
        ("n129l_reg_ens2", "N129-L ens2 (Multi-corpus)", "n129l"),
        ("E14-wcls0", "E14-wcls0 (14 members)", "e14"),
        ("Plain-5", "Plain-5", "p5"),
        ("Plain-5 + n129", "Plain-5 + N129", "p5n"),
    ]
    labels_a = [lbl for _, lbl, _ in arms_a]
    keys_a = [k for k, _, _ in arms_a]
    min8_vals = [float(df.loc[k, "min8"]) for k in keys_a]
    mean8_vals = [float(df.loc[k, "mean8"]) for k in keys_a]

    arms_b = [
        ("n137a_s0", "N137-A s0"),
        ("n129b_plain_s0", "N129-B plain s0"),
        ("n129b_reg_ens3", "N129-B reg ens3"),
        ("n129l_plain_s0", "N129-L plain s0"),
        ("n129l_reg_ens2", "N129-L reg ens2"),
        ("n129_ens5_reg", "N129 reg ens5"),
    ]
    resid_vals = [float(df.loc[k, "resid_E14"]) for k, _ in arms_b]
    resid_lbls = [lbl for _, lbl in arms_b]

    mk_order = ["CD16", "CD14", "CD3", "CD45", "CD123", "CD56", "HLA-DR", "CD19"]
    pv = df_pm.pivot(index="marker", columns="arm", values="r").loc[mk_order]

    pal = pfig.colors(
        ["N137-A ctrl", "N129 ConvNeXt-B", "N129 ConvNeXt-L", "Plain-5 + N129", "Plain-5"],
        baseline=["N137-A ctrl", "Plain-5"],
        primary="N129 ConvNeXt-B",
        root=ROOT,
        persist=False,
    )
    c_ctrl, c_b, c_l, c_p5n, c_p5 = pal[0], pal[1], pal[2], pal[3], pal[4]

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=90, slide_mm="full", width_ratios=(1.1, 0.95, 1.25))

        x0 = np.arange(len(arms_a))
        w = 0.36
        ax0.bar(x0 - w / 2, min8_vals, width=w, color=c_b, edgecolor="black", linewidth=0.5 * pfig.K, label="min8 (CD19)")
        ax0.bar(x0 + w / 2, mean8_vals, width=w, color=c_l, edgecolor="black", linewidth=0.5 * pfig.K, label="mean8 (8 markers)")
        ax0.axhline(0.411, linestyle="--", linewidth=0.8 * pfig.K, color="#444444", label="min8 bar (0.411)")
        ax0.set(ylabel="Pearson r", ylim=(0.0, 0.78), xticks=x0)
        ax0.set_xticklabels(["N137-A\n(BSCCM)", "N129-B\nens3", "N129-L\nens2", "E14-\nwcls0", "Plain-5", "Plain-5\n+N129"])
        for tk in ax0.get_xticklabels():
            tk.set_text(tk.get_text().replace("\n", " "))
        ax0.set_xticklabels(["N137-A", "N129-B", "N129-L", "E14-w0", "Plain-5", "P5+N129"])
        for tk in ax0.get_xticklabels():
            tk.set(rotation=30, ha="right", rotation_mode="anchor")
        ax0.legend(loc="upper left", frameon=False)

        x1 = np.arange(len(arms_b))
        cols_b = [c_ctrl] + [c_b, c_b, c_l, c_l, c_p5n]
        ax1.bar(x1, resid_vals, width=0.58, color=cols_b, edgecolor="black", linewidth=0.5 * pfig.K)
        ax1.axhline(0.85, linestyle="--", linewidth=0.9 * pfig.K, color="#2b6cb0", label="Keep gate (<0.85)")
        ax1.axhline(0.88, linestyle=":", linewidth=0.9 * pfig.K, color="#c53030", label="Kill bar (>=0.88)")
        ax1.set(ylabel="Residual r vs E14-wcls0", ylim=(0.75, 1.02), xticks=x1)
        ax1.set_xticklabels([lbl for _, lbl in arms_b])
        for tk in ax1.get_xticklabels():
            tk.set(rotation=30, ha="right", rotation_mode="anchor")
        ax1.legend(loc="lower left", frameon=False)

        x2 = np.arange(len(mk_order))
        w2 = 0.25
        ax2.bar(x2 - w2, pv["n137a_ens3"], width=w2, color=c_ctrl, edgecolor="black", linewidth=0.45 * pfig.K, label="N137-A ens3")
        ax2.bar(x2, pv["n129_ens5_reg"], width=w2, color=c_b, edgecolor="black", linewidth=0.45 * pfig.K, label="N129 reg ens5")
        ax2.bar(x2 + w2, pv["Plain-5 + n129"], width=w2, color=c_p5n, edgecolor="black", linewidth=0.45 * pfig.K, label="Plain-5 + N129")
        ax2.axhline(0.80, linestyle="--", linewidth=0.8 * pfig.K, color="#444444", label="r = 0.80 goal")
        ax2.set(ylabel="Mean Pearson r (b10/b01)", ylim=(0.0, 1.0), xticks=x2)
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
        title="Multi-corpus SIGReg SSL across four label-free microscopes does not decorrelate single-model errors vs E14-wcls0.",
        claim=(
            "Jointly pretraining ConvNeXt-B (200 epochs) and ConvNeXt-L (150 epochs) on BSCCM source-draw cells plus "
            "S-BIAD452, Cleanet A8, and S-BIAD505 label-free crops yields residual error correlations of 0.944-0.976 "
            "versus E14-wcls0 (failing the <0.85 decorrelation gate and exceeding the 0.88 kill bar), with mean single-model "
            "min8 = 0.391 (ConvNeXt-B reg) and 0.402 (ConvNeXt-L reg), though adding N129 to Plain-5 + N137-A nudges "
            "ensemble min8 to 0.4237."
        ),
        method=(
            "Per-corpus 3-channel patchify stems feed a shared ConvNeXt-B (200 epochs) or ConvNeXt-L (150 epochs) SIGReg "
            "trunk across BSCCM source-draw LED+phase cells and pure label-free crops from S-BIAD452, Cleanet A8, and "
            "S-BIAD505, strictly excluding held-out draw images. Fine-tuning uses plain or N137-A regularized recipes with "
            "w_cls=0 on b01."
        ),
        params={
            "encoders": "ConvNeXt-B 200 ep (3 seeds), ConvNeXt-L 150 ep (2 reg + 1 plain seed)",
            "residual r vs E14-wcls0": "0.9443-0.9760 across all N129 models (gate <0.85, kill >=0.88)",
            "min8 / mean8 (ens)": "N129-B ens3 0.3981 / 0.6661; N129-L ens2 0.4078 / 0.6602; Plain-5+N129 0.4227 / 0.6794",
            "highlight single marker": "n129b_plain_s0 CD123 0.6512; n129l_plain_s0 bal_z 0.6800",
        },
        panels={
            "a": {
                "legend": "Min-of-8 (CD19) and mean-of-8 Pearson r for N129 ensembles versus N137-A, E14-wcls0, Plain-5, and Plain-5 + N129.",
                "why": "Comparing standalone and ensemble correlations shows that multi-corpus SSL does not beat in-domain B400 encoders alone.",
            },
            "b": {
                "legend": "Residual error correlation relative to E14-wcls0 across N129 runs against pre-registered keep (<0.85) and kill (>=0.88) lines.",
                "why": "High residual correlation (0.944-0.976) demonstrates that fine-tuning on one BSCCM draw re-aligns errors to the same draw-specific signal.",
            },
            "c": {
                "legend": "Per-marker mean Pearson r (b10/b01) across all eight surface markers.",
                "why": "Marker profiles confirm uniform behavior across abundant and dim markers relative to BSCCM-only ensembles.",
            },
        },
        arrangement="Panel a summarises min8 and mean8, panel b tests the residual-decorrelation gate, and panel c resolves all eight surface markers.",
    )
    print("DELIVERED:", OUT / "BSCCM_N129_multicorpus_ssl")


if __name__ == "__main__":
    main()
