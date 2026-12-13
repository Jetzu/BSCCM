"""Origin: cc (Claude Code, 2026-12-13) - Clean figure for N146 multi-donor external expansion (BBBC045 + Guck OSF 3zkvw).
Purpose: Deliver BSCCM_N146_multidonor_expansion to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: BSCCM 6-lineage balanced accuracy across 3 matched seeds comparing Reg. ConvNeXt-B,
    Logit-adj. multi-label, Dual-zoom + ResMLP, and + External donors (BBBC045 + RT-DC).
  - Panel b: BSCCM 6-lineage macro PR-AUC across the same four 3-seed arms.
  - Panel c: ImageStream unseen-donor LODO (S-BIAD452: 2 donors vs + 13 BBBC045 = 15 donors) across
    n = 3 held-out donors on 4-lineage bal. acc., 5-lineage bal. acc., 4-lineage PR-AUC, and 9-marker r.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N146-multi-donor-external-lineage-expansion-b"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n146_scores.csv"
LODO_CSV = RES / "BSCCM_n146_lodo_summary.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    dl = pd.read_csv(LODO_CSV)

    arm_specs = [
        ("Reg. ConvNeXt-B", [f"n137a_s{s}" for s in range(3)]),
        ("Logit-adj. multi-label", [f"n142a_s{s} [lin]" for s in range(3)]),
        ("Dual-zoom + ResMLP", [f"n144_s{s} [lin]" for s in range(3)]),
        ("+ External donors", [f"n146_s{s} [lin]" for s in range(3)]),
    ]
    arm_names = [a for a, _ in arm_specs]
    g_bal = [100.0 * sc.loc[k, "bal_raw"].to_numpy(float) for _, k in arm_specs]
    g_pr = [sc.loc[k, "macro_prauc"].to_numpy(float) for _, k in arm_specs]
    cols = pfig.colors(arm_names, baseline=["Logit-adj. multi-label"], primary="+ External donors", root=ROOT, persist=False)

    d_only = dl[dl["arm"] == "ifconly"].sort_values("donor")
    d_15 = dl[dl["arm"] == "ifcbbbc"].sort_values("donor")
    lodo_metrics = [("4-lin. bal. acc.", "bal4_raw"), ("4-lin. PR-AUC", "prauc4"), ("5-lin. bal. acc.", "bal5_raw"), ("9-marker r", "macro_r")]
    v2 = [float(d_only[c].mean()) for _, c in lodo_metrics]
    v15 = [float(d_15[c].mean()) for _, c in lodo_metrics]
    sd2 = [float(d_only[c].std(ddof=1)) for _, c in lodo_metrics]
    sd15 = [float(d_15[c].std(ddof=1)) for _, c in lodo_metrics]
    pal_c = pfig.colors(["2 ImageStream donors", "15 donors (+ external)"], baseline=["2 ImageStream donors"], primary="15 donors (+ external)", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=88, slide_mm="full", width_ratios=(1.0, 1.0, 1.15))

        pfig.bar(ax0, g_bal, cols, names=arm_names, err="sd")
        ax0.set(ylabel="6-lineage balanced accuracy (%)", ylim=(58.0, 72.0))
        ax0.tick_params(axis="x", labelrotation=24)
        pfig.stats_vs_ref(ax0, "Logit-adj. multi-label", paired=True)

        pfig.bar(ax1, g_pr, cols, names=arm_names, err="sd")
        ax1.set(ylabel="6-lineage macro PR-AUC", ylim=(0.64, 0.70))
        ax1.tick_params(axis="x", labelrotation=24)
        pfig.stats_vs_ref(ax1, "Logit-adj. multi-label", paired=True)

        x2 = np.arange(len(lodo_metrics))
        w = 0.36
        ax2.bar(x2 - w / 2, v2, yerr=sd2, width=w, color=pal_c[0], edgecolor="black", linewidth=0.55 * pfig.K, capsize=2.5, label="2 ImageStream donors")
        ax2.bar(x2 + w / 2, v15, yerr=sd15, width=w, color=pal_c[1], edgecolor="black", linewidth=0.55 * pfig.K, capsize=2.5, label="15 donors (+ external)")
        ax2.set(ylabel="Unseen-donor LODO score", ylim=(0.45, 0.98), xticks=x2)
        ax2.set_xticklabels([lbl for lbl, _ in lodo_metrics], rotation=24, ha="right")
        ax2.legend(loc="upper right", frameon=False)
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
        stem=str(OUT / "BSCCM_N146_multidonor_expansion"),
        venue="nature",
        fig_no="18",
        source=[str(SC_CSV.relative_to(ROOT)), str(LODO_CSV.relative_to(ROOT))],
        title="Multi-donor external lineage expansion (13 ImageStream donors and 100 RT-DC sessions) improves donor-1/2 PR-AUC while hitting cross-instrument limits.",
        claim=(
            f"Expanding joint lineage training with 96,063 ImageStream cells (13 external donors) and 16,060 RT-DC cells "
            f"(100 sessions) achieves BSCCM 3-seed 6-lineage balanced accuracy {np.mean(g_bal[3]):.1f}% (vs {np.mean(g_bal[1]):.1f}% "
            f"Logit-adjusted multi-label) and macro PR-AUC {np.mean(g_pr[3]):.3f} (vs {np.mean(g_pr[1]):.3f}); in leave-one-donor-out "
            f"ImageStream testing, scaling from 2 to 15 training donors raises mean 4-lineage balanced accuracy from {v2[0]:.3f} to {v15[0]:.3f}."
        ),
        method=(
            "BSCCM models add dedicated 3-channel stems for ImageStream (brightfield + darkfield) and RT-DC (brightfield) "
            "external packs feeding the shared ConvNeXt-B backbone and masked 6-lineage classifier head (weight 0.3, n = 3 matched seeds). "
            "Leave-one-donor-out evaluation trains ConvNeXt-B with DropPath 0.3 and EMA 0.995 on 2 vs 15 ImageStream donors and tests on each held-out donor."
        ),
        params={
            "BSCCM 3-seed bal. acc.": f"+ External {np.mean(g_bal[3]):.2f}% vs Logit-adj. {np.mean(g_bal[1]):.2f}%",
            "BSCCM 3-seed PR-AUC": f"+ External {np.mean(g_pr[3]):.4f} vs Logit-adj. {np.mean(g_pr[1]):.4f}",
            "LODO 2 vs 15 donors (4-lin bal)": f"{v2[0]:.4f} vs {v15[0]:.4f}",
            "LODO 2 vs 15 donors (9-marker r)": f"{v2[3]:.4f} vs {v15[3]:.4f}",
        },
        panels={
            "a": {"legend": "BSCCM inductive 6-lineage balanced accuracy across 3 matched seeds per arm (mean +/- s.d.; Holm-adjusted paired t-tests vs Logit-adj. multi-label).", "why": "Tests whether cross-instrument external WBC donors lift cross-draw balanced accuracy on BSCCM."},
            "b": {"legend": "BSCCM 6-lineage macro PR-AUC across the same four 3-seed arms.", "why": "Evaluates threshold-free precision-recall ranking with external supervision."},
            "c": {"legend": "ImageStream leave-one-donor-out unseen-donor generalization comparing 2 training donors vs 15 donors (n = 3 held-out donors, mean +/- s.d.).", "why": "Tests scaling within the same imaging flow cytometry modality across 13 added human donors."},
        },
        arrangement="Panels a-b compare BSCCM 6-lineage classification across matched seeds; panel c tests 2-to-15 donor scaling in ImageStream LODO.",
    )
    print("DELIVERED:", OUT / "BSCCM_N146_multidonor_expansion")


if __name__ == "__main__":
    main()
