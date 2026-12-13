"""Origin: cc (Claude Code, 2026-12-13) - Clear 3-panel synthesis of unpaired training regimes (Scenario A + B1 + B2).
Purpose: Deliver BSCCM_pairing_regimes_overview to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: 1-to-1 Unpaired bag matching on BSCCM (Paired 1-cell through FOV ~8, Bag 16, Bag 64+, Slide, and constant-mix disjoint halves).
  - Panel b: Not 1-to-1 & Unpaired on S-BIAD452 (unseen-donor 9-marker Pearson r: Paired 100%, constant mix K=1, K=4/16/64 shifted aliquots, +1%/5% anchors).
  - Panel c: Not 1-to-1 & Unpaired on S-BIAD452 (unseen-donor 5-lineage balanced accuracy across the same seven regimes).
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

BSCCM_CSV = RES / "BSCCM_n145_bsccm_scores.csv"
B2_SUM_CSV = RES / "BSCCM_n145_b2_summary.csv"
B2_DON_CSV = RES / "BSCCM_n145_b2_per_donor.csv"


def main():
    sc_a = pd.read_csv(BSCCM_CSV).set_index("arm")
    sc_b2 = pd.read_csv(B2_SUM_CSV).set_index("arm")
    df_d = pd.read_csv(B2_DON_CSV)

    # Panel a: BSCCM 1-to-1 unpaired bag sweep + constant-mix disjoint control
    a_order = ["bag1", "bag4", "bagfov", "bag16", "bag64", "bag256", "bagslide", "b1disjoint"]
    a_labels = ["Paired (1)", "Bag (4)", "FOV (~8)", "Bag (16)", "Bag (64)", "Bag (256)", "Slide (~26k)", "Disjoint (const.)"]
    a_mean8 = np.array([float(sc_a.loc[k, "mean8"]) for k in a_order])
    a_rec = np.array([float(sc_a.loc[k, "helma_rec_sum"]) for k in a_order])

    # Panels b & c: S-BIAD452 LODO not-1-to-1 & unpaired (3 held-out donors)
    b_arms = ["paired", "k1", "k4", "k16", "k64", "k16_a1", "k16_a5"]
    b_labels = ["Paired", "Const. (K=1)", "K=4 aliq.", "K=16 aliq.", "K=64 aliq.", "K=16 +1%", "K=16 +5%"]

    groups_r = [df_d[df_d["arm"] == a].sort_values("donor")["macro_r"].to_numpy(float) for a in b_arms]
    groups_bal = [100.0 * df_d[df_d["arm"] == a].sort_values("donor")["bal_acc5"].to_numpy(float) for a in b_arms]

    pal = pfig.colors(
        ["Mean 8-marker r", "6-lineage recall", "Paired baseline", "Const. mix (K=1)", "Shifted aliq. (K>=4)", "+ Paired anchor"],
        baseline=["Paired baseline"],
        primary="Shifted aliq. (K>=4)",
        root=ROOT,
        persist=False,
    )
    c_r, c_rec, c_pair, c_k1, c_shift, c_anc = pal[0], pal[1], pal[2], pal[3], pal[4], pal[5]
    bar_cols = [c_pair, c_k1, c_shift, c_shift, c_shift, c_anc, c_anc]

    paired_r_mean = float(sc_b2.loc["paired", "macro_r"])
    k1_r_mean = float(sc_b2.loc["k1", "macro_r"])
    k16_r_mean = float(sc_b2.loc["k16", "macro_r"])
    k16a5_r_mean = float(sc_b2.loc["k16_a5", "macro_r"])
    paired_bal_mean = 100.0 * float(sc_b2.loc["paired", "bal_acc5"])
    k1_bal_mean = 100.0 * float(sc_b2.loc["k1", "bal_acc5"])
    k16_bal_mean = 100.0 * float(sc_b2.loc["k16", "bal_acc5"])
    k16a5_bal_mean = 100.0 * float(sc_b2.loc["k16_a5", "bal_acc5"])
    fov_pct = 100.0 * a_mean8[2] / a_mean8[0]

    def build():
        fig, (ax_a, ax_b, ax_c) = pfig.figure(1, 3, height_mm=92, slide_mm="full", width_ratios=(1.15, 1.0, 1.0))

        x_a = np.arange(len(a_order))
        ax_a.axvspan(-0.4, 3.4, color="#e6f4ea", alpha=0.60, zorder=0, label="Usable FOV bags (~90% kept)")
        ax_a.axvspan(3.6, 7.4, color="#fde8e8", alpha=0.50, zorder=0, label="Insufficient variation")
        ax_a.axhline(0.0, ls=":", lw=0.75, color="#777777")
        ax_a.axhline(0.80 * a_mean8[0], ls="--", lw=0.8, color="#555555", label=f"80% paired bar ({0.8*a_mean8[0]:.2f})")
        ax_a.plot(x_a[:7], a_mean8[:7], "-o", color=c_r, lw=1.6, ms=4.5, label="Mean 8-marker r")
        ax_a.plot(x_a[:7], a_rec[:7], "-s", color=c_rec, lw=1.5, ms=4.0, label="6-lineage recall")
        ax_a.plot(x_a[7:], a_mean8[7:], "o", color=c_r, ms=5.0)
        ax_a.plot(x_a[7:], a_rec[7:], "s", color=c_rec, ms=4.6)
        ax_a.set(ylabel="Pearson r or lineage recall", ylim=(-0.22, 0.78), xlim=(-0.45, 7.45), xticks=x_a)
        ax_a.set_xticklabels(a_labels, rotation=28, ha="right")
        ax_a.legend(loc="lower left", frameon=False, ncol=1)
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

        pfig.bar(ax_b, groups_r, bar_cols, names=b_labels, err="sd")
        ax_b.axhline(paired_r_mean, ls="--", lw=0.8, color="#555555")
        ax_b.set(ylabel="Unseen-donor 9-marker r", ylim=(0.0, 0.96))
        ax_b.tick_params(axis="x", labelrotation=28)
        pfig.stats_vs_ref(ax_b, "Const. (K=1)", paired=True)

        pfig.bar(ax_c, groups_bal, bar_cols, names=b_labels, err="sd")
        ax_c.axhline(paired_bal_mean, ls="--", lw=0.8, color="#555555", label=f"Paired ({paired_bal_mean:.1f}%)")
        ax_c.axhline(20.0, ls=":", lw=0.8, color="#888888", label="Chance (20%)")
        ax_c.set(ylabel="Unseen-donor 5-lineage bal. acc. (%)", ylim=(0.0, 102.0))
        ax_c.tick_params(axis="x", labelrotation=28)
        pfig.stats_vs_ref(ax_c, "Const. (K=1)", paired=True)

        for lt, ax in zip("abc", (ax_a, ax_b, ax_c), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_pairing_regimes_overview"),
        venue="nature",
        fig_no="14",
        source=[str(BSCCM_CSV.relative_to(ROOT)), str(B2_SUM_CSV.relative_to(ROOT)), str(B2_DON_CSV.relative_to(ROOT))],
        title="Unpaired label-free alignment works within small fields of view or across composition-shifted aliquots, whereas constant disjoint pools collapse.",
        claim=(
            f"Under 1-to-1 unpaired matching within natural BSCCM fields of view (~8 cells), distribution alignment retains "
            f"{fov_pct:.1f}% of paired 8-marker correlation ({a_mean8[2]:.3f} vs {a_mean8[0]:.3f}) before collapsing at >=64 cells "
            f"({a_mean8[4]:.3f}) and constant-mix disjoint halves ({a_mean8[7]:.3f}). For completely separate cells (not 1-to-1, "
            f"unpaired on S-BIAD452 across n = 3 unseen donors), constant composition (K = 1) drops to r = {k1_r_mean:.3f} and "
            f"{k1_bal_mean:.1f}% five-lineage balanced accuracy, whereas varying cell-type mix across K = 16 aliquots recovers "
            f"r = {k16_r_mean:.3f} ({k16_bal_mean:.1f}% acc.) and adding 5% paired cells reaches r = {k16a5_r_mean:.3f} ({k16a5_bal_mean:.1f}% acc., vs paired {paired_r_mean:.3f} / {paired_bal_mean:.1f}%)."
        ),
        method=(
            "Panel a evaluates ConvNeXt-B models trained strictly on single-stain BSCCM slides with exact 1D Wasserstein-2 "
            "plus bag-mean loss across bag sizes (k = 1 to whole-slide ~26k cells) and constant-composition disjoint FOV halves "
            "(not 1-to-1). Panels b-c train ConvNeXt-B models under leave-one-donor-out cross-validation across three ImageStream "
            "donors (S-BIAD452, 9 surface markers) comparing 100% paired training against unpaired Sinkhorn optimal-transport "
            "matching across K = 1, 4, 16, or 64 composition-shifted aliquots (Dirichlet-weighted subsampling over coarse cell types), "
            "with or without 1% or 5% paired anchor cells."
        ),
        params={
            "BSCCM 1-to-1 unpaired FOV": f"Mean 8-marker r={a_mean8[2]:.4f} ({fov_pct:.1f}% of paired {a_mean8[0]:.4f}), 6-lin. recall={a_rec[2]:.4f}",
            "BSCCM disjoint halves (const. mix)": f"Mean 8-marker r={a_mean8[7]:.4f}, 6-lin. recall={a_rec[7]:.4f}",
            "S-BIAD452 LODO Paired (3 donors)": f"9-marker r={paired_r_mean:.4f}, 5-lineage bal. acc.={paired_bal_mean:.1f}%",
            "S-BIAD452 LODO Const. mix (K=1)": f"9-marker r={k1_r_mean:.4f}, 5-lineage bal. acc.={k1_bal_mean:.1f}%",
            "S-BIAD452 LODO Shifted (K=16 / +5% pair)": f"r={k16_r_mean:.4f} / {k16a5_r_mean:.4f}; bal. acc.={k16_bal_mean:.1f}% / {k16a5_bal_mean:.1f}%",
        },
        panels={
            "a": {
                "legend": "Cross-draw BSCCM mean 8-marker Pearson r and 6-lineage recall across increasing 1-to-1 unpaired bag sizes and constant-mix disjoint halves (green zone: usable <=16 cells; red zone: regime collapse >=64 cells).",
                "why": "Shows directly that 1-to-1 unpaired training keeps ~90% of paired performance inside small FOV bags but collapses when bags become large or disjoint at constant composition.",
            },
            "b": {
                "legend": "Unseen-donor 9-marker Pearson r on S-BIAD452 under completely separate unpaired cell pools (mean +/- s.d., circles n = 3 held-out donors; dashed line paired baseline; paired t-tests vs Const. K=1 with Holm correction).",
                "why": "Demonstrates that varying cell-type proportions across aliquots (K = 4 to 64) and adding sparse paired anchors (1%-5%) rescue not-1-to-1 unpaired alignment.",
            },
            "c": {
                "legend": "Unseen-donor 5-lineage balanced accuracy on S-BIAD452 across the same seven regimes (mean +/- s.d., n = 3 donors; dotted line 20% chance, dashed line paired baseline).",
                "why": "Confirms that downstream 5-lineage cell classification recovers alongside surface-marker alignment.",
            },
        },
        arrangement="Panel a resolves 1-to-1 unpaired bag-size scaling on BSCCM; panels b and c quantify not-1-to-1 unpaired recovery with composition shifts and paired anchors on S-BIAD452.",
    )
    print("DELIVERED:", OUT / "BSCCM_pairing_regimes_overview")


if __name__ == "__main__":
    main()
