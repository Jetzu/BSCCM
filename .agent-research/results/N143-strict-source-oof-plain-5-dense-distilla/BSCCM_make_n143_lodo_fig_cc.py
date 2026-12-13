"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N143 S-BIAD452 cross-donor LODO check.
Purpose: Deliver BSCCM_N143_cross_donor_lodo to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Donor generalization decay (in-session vs other-session vs unseen-donor macro r) for ResNet50 vs Reg ConvNeXt-B.
  - Panel b: Per-marker unseen-donor Pearson r across all 9 S-BIAD452 surface markers (paired bars).
  - Panel c: Cross-donor 5-lineage balanced accuracy (source-frozen GMM gates on CD3, CD19, CD56, CD14, CD15).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SUM_CSV = RES / "BSCCM_n143_lodo_summary.csv"
PM_CSV = RES / "BSCCM_n143_lodo_per_marker.csv"


def main():
    df_s = pd.read_csv(SUM_CSV)
    df_p = pd.read_csv(PM_CSV)

    stages = ["In-session", "Same-donor session 2", "Unseen donor"]
    r50_s = df_s[df_s["arch"] == "resnet50"][["r_in_session", "r_other_session", "r_other_donor"]].mean().to_numpy(float)
    cb_s = df_s[df_s["arch"] == "cnxb_reg"][["r_in_session", "r_other_session", "r_other_donor"]].mean().to_numpy(float)
    r50_sd = df_s[df_s["arch"] == "resnet50"][["r_in_session", "r_other_session", "r_other_donor"]].std(ddof=1).to_numpy(float)
    cb_sd = df_s[df_s["arch"] == "cnxb_reg"][["r_in_session", "r_other_session", "r_other_donor"]].std(ddof=1).to_numpy(float)

    mk_order = ["CD15", "CD45", "CD3", "Siglec8", "CD14", "CD56", "CD8", "CD19", "CD4"]
    pv = df_p.groupby(["marker", "arch"])["r_other_donor"].mean().unstack().loc[mk_order]

    lin_r50 = df_s[df_s["arch"] == "resnet50"][["lin5_bal_in", "lin5_bal_other_donor"]].mean().to_numpy(float)
    lin_cb = df_s[df_s["arch"] == "cnxb_reg"][["lin5_bal_in", "lin5_bal_other_donor"]].mean().to_numpy(float)

    pal = pfig.colors(["ResNet-50", "Reg. ConvNeXt-B"], baseline=["ResNet-50"], primary="Reg. ConvNeXt-B", root=ROOT, persist=False)
    c_r50, c_cb = pal[0], pal[1]

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=84, slide_mm="full", width_ratios=(1.0, 1.35, 0.9))

        x0 = np.arange(len(stages))
        w = 0.34
        ax0.bar(x0 - w / 2, r50_s, yerr=r50_sd, width=w, color=c_r50, edgecolor="black", linewidth=0.6, label="ResNet-50", capsize=2.5)
        ax0.bar(x0 + w / 2, cb_s, yerr=cb_sd, width=w, color=c_cb, edgecolor="black", linewidth=0.6, label="Reg. ConvNeXt-B", capsize=2.5)
        ax0.axhline(0.80, ls="--", lw=0.9, color="#666666")
        ax0.set(xticks=x0, xticklabels=stages, ylabel="Macro Pearson r (9 markers)", ylim=(0.0, 1.0))
        ax0.tick_params(axis="x", labelrotation=12)
        ax0.legend(frameon=False, loc="upper right")
        ax0.spines["top"].set_visible(False); ax0.spines["right"].set_visible(False)

        x1 = np.arange(len(mk_order))
        ax1.bar(x1 - w / 2, pv["resnet50"].to_numpy(float), width=w, color=c_r50, edgecolor="black", linewidth=0.6)
        ax1.bar(x1 + w / 2, pv["cnxb_reg"].to_numpy(dtype=float) if False else pv["cnxb_reg"].to_numpy(float), width=w, color=c_cb, edgecolor="black", linewidth=0.6)
        ax1.axhline(0.80, ls="--", lw=0.9, color="#666666")
        ax1.set(xticks=x1, xticklabels=mk_order, ylabel="Unseen-donor Pearson r", ylim=(0.0, 1.0))
        ax1.tick_params(axis="x", labelrotation=28)
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

        x2 = np.arange(2)
        ax2.bar(x2 - w / 2, lin_r50, width=w, color=c_r50, edgecolor="black", linewidth=0.6)
        ax2.bar(x2 + w / 2, lin_cb, width=w, color=c_cb, edgecolor="black", linewidth=0.6)
        ax2.set(xticks=x2, xticklabels=["In-session", "Unseen donor"], ylabel="5-lineage balanced acc.", ylim=(0.0, 1.0))
        ax2.tick_params(axis="x", labelrotation=12)
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N143_cross_donor_lodo"),
        venue="nature",
        fig_no="6",
        source=[str(SUM_CSV.relative_to(ROOT)), str(PM_CSV.relative_to(ROOT))],
        title="Dense multi-marker S-BIAD452 imaging still drops across donors, confirming an instrumental biological barrier below 0.80.",
        claim=(
            "Even on S-BIAD452 with dense nine-marker joint ground truth and zero FOV background noise, unseen-donor "
            "macro Pearson r drops from 0.8878 to 0.4955 for ResNet-50 and reaches 0.5235 for Regularized ConvNeXt-B "
            "(DropPath 0.3, EMA 0.995; gaining on 7 of 9 markers), while unseen-donor 5-lineage balanced accuracy reaches 0.6007."
        ),
        method=(
            "Two independent early-session donor runs (donor 1 early, donor 2 early) of S-BIAD452 brightfield plus scatter "
            "plus darkfield (274,050 total packed cells, dense 9-marker supervision) were trained for 15 epochs with either "
            "ResNet-50 or Regularized ConvNeXt-B (drop_path 0.3, EMA 0.995) and evaluated on in-session 20% held-out cells, same-donor "
            "second acquisition sessions, and completely unseen donor samples. Five-lineage evaluation applies GMM valley "
            "thresholds frozen strictly on the training sample."
        ),
        params={
            "dataset": "S-BIAD452 ImageStream (9 markers jointly measured per cell)",
            "training donors evaluated": "2 (donor 1 early, donor 2 early)",
            "Reg. ConvNeXt-B settings": "drop_path=0.3, EMA=0.995, 15 epochs",
            "unseen-donor macro r": "0.5235 Reg. ConvNeXt-B vs 0.4955 ResNet-50 (0.5874 on donor 1)",
            "CD19 / CD4 unseen-donor r": "CD19 0.2880 / 0.2891; CD4 0.2048 vs 0.0896",
        },
        panels={
            "a": {
                "legend": (
                    "Macro Pearson r across nine markers from in-session held-out cells to same-donor second acquisition "
                    "and unseen donors (mean ± s.d., n = 2 training donors). Dashed line shows the r = 0.80 target."
                ),
                "why": (
                    "Comparing generalization decay across two clean multi-marker training donors separates sparse-label "
                    "artifacts from genuine cross-donor label-free signal limits."
                ),
            },
            "b": {
                "legend": (
                    "Mean unseen-donor Pearson r per surface marker for ResNet-50 and Regularized ConvNeXt-B (n = 2 training "
                    "donors). Dashed line marks r = 0.80."
                ),
                "why": (
                    "Per-marker bars show Regularized ConvNeXt-B improves 7 of 9 markers across donors while CD19 stays at "
                    "0.288 even without FOV background error."
                ),
            },
            "c": {
                "legend": (
                    "Source-frozen 5-lineage balanced accuracy (CD3, CD19, CD56, CD14, CD15) in-session versus on unseen "
                    "donors (mean across n = 2 training donors)."
                ),
                "why": (
                    "Jointly measured external donor cells corroborate that cross-donor 5-to-6-lineage accuracy without "
                    "target-donor calibration clusters near 0.60-0.67."
                ),
            },
        },
        arrangement=(
            "Panel a tracks overall cross-session and cross-donor decay, panel b resolves individual markers across unseen "
            "donors, and panel c measures downstream 5-lineage classification transfer."
        ),
    )
    print("DELIVERED N143 LODO FIGURE TO:", OUT / "BSCCM_N143_cross_donor_lodo")


if __name__ == "__main__":
    main()
