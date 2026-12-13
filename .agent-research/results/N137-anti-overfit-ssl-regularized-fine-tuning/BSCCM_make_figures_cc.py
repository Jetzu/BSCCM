"""Origin: cc (Claude Code, 2026-12-11) - Publication figures for N134-N137 findings via pfig.deliver.
Purpose: Build two Nature-register paper + 16:9 slide figures (4K PNG, SVG, JSON, MD) delivered to
/p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  1. BSCCM_N137_overfit_and_goal: (a) b10 HLA-DR Pearson r over epochs 1-10 across 3 seeds showing
     late-epoch overfitting in Control and N136 vs stability in N137-A and N134;
     (b) 3-seed paired common-11 GOAL Pearson r across Control, N137-A, N137-B, N134, and N136.
  2. BSCCM_N137_marker_tradeoffs: (a) signed 3-seed per-marker delta r heatmap relative to Control
     across all 8 single markers + within-FOV mean8; (b) 3-seed paired within-FOV mean8 comparison.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
WORK = Path(os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm"))
OUT.mkdir(parents=True, exist_ok=True)

N134_CSV = RES / "N134-within-fov-gar-pairwise-and-demeaned-los/BSCCM_n134_scores.csv"
N136_CSV = RES / "N136-within-draw-same-tube-multi-slide-optica/BSCCM_n136_scores.csv"
N137_CSV = RES / "N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_n137_scores.csv"

MARKERS = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]

EPOCH_RUNS = {
    "Plain ConvNeXt-B": ["n110_cnxb4_plain_s0_b10", "n110_cnxb4_plain_s1_b10", "n134_ctrl_b400_s2_b10"],
    "Reg. ConvNeXt-B": ["n137a_reg_s0_b10", "n137a_reg_s1_b10", "n137a_reg_s2_b10"],
    "Within-FOV GAR": ["n134_b400_wfgar_s0_b10", "n134_b400_wfgar_s1_b10", "n134_b400_wfgar_s2_b10"],
    "Slide-inv. CORAL+FFT": ["n136_b400_slideinv_s0_b10", "n136_b400_slideinv_s1_b10", "n136_b400_slideinv_s2_b10"],
}


def load_epoch_curves():
    rows = []
    curves = {}
    for label, run_names in EPOCH_RUNS.items():
        mat = []
        for s, rn in enumerate(run_names):
            lg = json.load(open(WORK / "runs" / rn / "result.json"))["log"]
            vals = [float(e["r/single:HLA-DR"]) for e in lg]
            assert len(vals) == 10, f"{rn} has {len(vals)} epochs"
            mat.append(vals)
            for ep, v in enumerate(vals, start=1):
                rows.append(dict(arm=label, seed=s, run=rn, epoch=ep, hladr_b10=v))
        curves[label] = np.asarray(mat, dtype=float)
    ep_csv = RES / "N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_n134_n137_epoch_hladr.csv"
    pd.DataFrame(rows).to_csv(ep_csv, index=False)
    return curves, ep_csv


def load_seed_tables():
    d134 = pd.read_csv(N134_CSV).set_index("arm")
    d136 = pd.read_csv(N136_CSV).set_index("arm")
    d137 = pd.read_csv(N137_CSV).set_index("arm")
    arms = {
        "Plain ConvNeXt-B": d137.loc[["ctrl_s0", "ctrl_s1", "ctrl_s2"]],
        "Reg. ConvNeXt-B": d137.loc[["n137a_s0", "n137a_s1", "n137a_s2"]],
        "Reg. + centered MSE": d137.loc[["n137b_s0", "n137b_s1", "n137b_s2"]],
        "Within-FOV GAR": d134.loc[["n134_s0", "n134_s1", "n134_s2"]],
        "Slide-inv. CORAL+FFT": d136.loc[["n136_s0", "n136_s1", "n136_s2"]],
    }
    return arms


def main():
    curves, ep_csv = load_epoch_curves()
    arms = load_seed_tables()

    arm_names = ["Plain ConvNeXt-B", "Reg. ConvNeXt-B", "Reg. + centered MSE", "Within-FOV GAR", "Slide-inv. CORAL+FFT"]
    short_names = ["Plain", "Reg.", "Reg.+cMSE", "FOV-GAR", "Slide-inv."]
    cols_map = dict(zip(
        arm_names,
        pfig.colors(arm_names, baseline=["Plain ConvNeXt-B"], primary="Reg. ConvNeXt-B", root=ROOT, persist=False),
    ))
    bar_cols = [cols_map[k] for k in arm_names]

    curve_order = ["Plain ConvNeXt-B", "Reg. ConvNeXt-B", "Within-FOV GAR", "Slide-inv. CORAL+FFT"]
    offsets = {"Plain ConvNeXt-B": -0.09, "Reg. ConvNeXt-B": -0.03, "Within-FOV GAR": 0.03, "Slide-inv. CORAL+FFT": 0.09}
    curve_short = {
        "Plain ConvNeXt-B": "Plain",
        "Reg. ConvNeXt-B": "Reg.",
        "Within-FOV GAR": "FOV-GAR",
        "Slide-inv. CORAL+FFT": "Slide-inv.",
    }
    epochs = np.arange(1, 11, dtype=float)

    def build_fig1():
        fig, (ax0, ax1) = pfig.figure(1, 2, height_mm=72, slide_mm="full", width_ratios=(1.15, 1.0))
        for name in curve_order:
            mat = curves[name]
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1)
            pfig.line(ax0, epochs + offsets[name], mu, cols_map[name], label=curve_short[name], err=sd)
        ax0.set(xlabel="Training epoch", ylabel="Held-out HLA-DR r (Test Draw 0)",
                xlim=(0.5, 10.5), xticks=np.arange(1, 11, 1), ylim=(0.30, 0.58))
        ax0.legend(frameon=False, loc="lower right", ncols=2, handlelength=1.4)

        goal_groups = [arms[k]["GOAL"].to_numpy(dtype=float) for k in arm_names]
        pfig.bar(ax1, goal_groups, bar_cols, names=short_names, err="sd")
        ax1.set(ylabel="Mean 11-target Pearson r", ylim=(0.64, 0.725))
        ax1.tick_params(axis="x", labelrotation=15)
        pfig.stats_vs_ref(ax1, "Plain", paired=True)
        return fig

    pfig.deliver(
        build_fig1,
        stem=str(OUT / "BSCCM_N137_overfit_and_goal"),
        venue="nature",
        fig_no="1",
        source=[
            str(ep_csv.relative_to(ROOT)),
            str(N134_CSV.relative_to(ROOT)),
            str(N136_CSV.relative_to(ROOT)),
            str(N137_CSV.relative_to(ROOT)),
        ],
        title="Stochastic depth and LED dropout halt late-epoch overfitting and raise ConvNeXt-B correlation.",
        claim=(
            "Adding ConvNeXt stochastic depth (0.3), training-time LED dropout (0.2), "
            "flat-field cross-slide FFT (radius 2), gentle multi-slide CORAL (0.02), and weight EMA (0.995) "
            "eliminates the epoch 6–10 HLA-DR overfitting drop and raises 3-seed mean 11-target Pearson r "
            "from 0.6888 to 0.6937 (single-seed maximum 0.6989)."
        ),
        method=(
            "All five arms fine-tuned the identical 400-epoch in-domain ConvNeXt-Base SIGReg encoders "
            "for 10 epochs (batch size 256, learning rate 5e-4, "
            "cell-class weight 0.5 on Test Draw 0 and 0.0 on Test Draw 1) across three matched seeds (0, 1, 2) on targets_v5cx_v10.npz. "
            "Panel a extracts per-epoch held-out Test Draw 0 HLA-DR Pearson r from each training log. "
            "Panel b aggregates final-epoch 11-target Pearson r (mean of both test draws)."
        ),
        params={
            "backbone": "ConvNeXt-Base (400-epoch SIGReg SSL, 89M parameters)",
            "seeds per arm": 3,
            "epochs": 10,
            "learning rate": 5e-4,
            "Reg. ConvNeXt-B": "drop_path=0.3, led_drop=0.2, fft_mix=0.5, fft_rad=2, slide_coral=0.02, ema=0.995",
            "Reg. + centered MSE": "adds fov_batch=32, within-FOV gradient/amplitude loss=0.30",
            "Within-FOV GAR": "fov_batch=16, within-FOV GAR=0.60, cosine=0.50, ema=0.995",
            "Slide-inv. CORAL+FFT": "slide_coral=0.10, fft_mix=0.5, fft_rad=12, heavy-tail=4, ema=0.995",
        },
        panels={
            "a": {
                "legend": (
                    "Held-out Test Draw 0 HLA-DR Pearson correlation across epochs 1–10 for four ConvNeXt-B recipes. "
                    "Points show the mean and error bars the s.d. over n = 3 independent seeds. "
                    "Plain ConvNeXt-B and Slide-inv. CORAL+FFT peak at epochs 5–7 and decline by epoch 10, whereas Reg. ConvNeXt-B and Within-FOV GAR remain stable."
                ),
                "why": (
                    "A final-epoch bar chart conceals the non-monotonic epoch 6–10 collapse in Plain and Slide-invariant arms; "
                    "epoch-resolved curves with seed s.d. error bars display the overfitting trajectory directly."
                ),
            },
            "b": {
                "legend": (
                    "Final-epoch 11-target Pearson correlation (mean of Test Draw 0 and Test Draw 1) across five arms. "
                    "Bars show the mean ± s.d. and open circles individual seeds (n = 3 matched seeds per arm). "
                    "Two-sided paired t-tests against Plain ConvNeXt-B with Holm adjustment (k = 4); *P < 0.05, **P < 0.01, ns, not significant."
                ),
                "why": (
                    "Three matched seeds per arm are too few for a density estimate; bars with open-circle seed "
                    "points and paired significance tests show every replicate alongside the mean and s.d."
                ),
            },
        },
        arrangement=(
            "Panel a reveals the temporal overfitting mechanism across training epochs, whereas panel b "
            "summarizes the final two-direction cross-draw correlation outcome across all five arms; no values repeat."
        ),
    )

    delta_arms = ["Reg. ConvNeXt-B", "Reg. + centered MSE", "Within-FOV GAR", "Slide-inv. CORAL+FFT"]
    delta_rows = ["Reg.", "Reg.+cMSE", "FOV-GAR", "Slide-inv."]
    hm_cols = MARKERS + ["wf_mean8"]
    hm_col_labels = MARKERS + ["Within-FOV\nmean 8"]

    ctrl_means = np.array([arms["Plain ConvNeXt-B"][c].mean() for c in hm_cols], dtype=float)
    delta_mat = np.zeros((len(delta_arms), len(hm_cols)), dtype=float)
    for i, a_name in enumerate(delta_arms):
        arm_means = np.array([arms[a_name][c].mean() for c in hm_cols], dtype=float)
        delta_mat[i] = arm_means - ctrl_means

    def build_fig2():
        fig, (ax0, ax1) = pfig.figure(2, 1, height_mm=124, slide_mm="full", height_ratios=(1.0, 1.0))
        pfig.heatmap(
            ax0, delta_mat, delta_rows, hm_col_labels,
            cmap=pfig.cmap("house", kind="diverging").reversed(), vmin=-0.10, vmax=0.10,
            label="Delta Pearson r vs Plain", values="{:+.3f}",
        )
        ax0.tick_params(axis="x", labelrotation=0)
        for lbl in ax0.get_xticklabels():
            lbl.set_ha("center")

        wf_groups = [arms[k]["wf_mean8"].to_numpy(dtype=float) for k in arm_names]
        pfig.bar(ax1, wf_groups, bar_cols, names=short_names, err="sd")
        ax1.set(ylabel="Within-FOV mean 8-marker r", ylim=(0.65, 0.745))
        pfig.stats_vs_ref(ax1, "Plain", paired=True)
        return fig

    pfig.deliver(
        build_fig2,
        stem=str(OUT / "BSCCM_N137_marker_tradeoffs"),
        venue="nature",
        fig_no="2",
        source=[
            str(N134_CSV.relative_to(ROOT)),
            str(N136_CSV.relative_to(ROOT)),
            str(N137_CSV.relative_to(ROOT)),
        ],
        title="Regularized fine-tuning raises six markers whereas FOV batching penalizes rare CD123 across seeds.",
        claim=(
            "Relative to the 3-seed Plain ConvNeXt-B control, Regularized ConvNeXt-B improves six of eight single markers "
            "(CD56 +0.017, HLA-DR +0.016, CD45 +0.009, CD3 +0.006) and raises within-FOV mean 8-marker r from 0.7022 "
            "to 0.7122, whereas both FOV-batched arms (Within-FOV GAR and Reg. + centered MSE) sharply reduce rare-positive CD123 "
            "(-0.087 and -0.093) even when cosine normalization is removed."
        ),
        method=(
            "Per-marker held-out Pearson correlations (mean of Test Draw 0 and Test Draw 1) and within-FOV demeaned "
            "correlations (FOVs with at least four measured cells) were averaged across three matched seeds "
            "(0, 1, 2) per arm. Panel a subtracts the 3-seed Plain ConvNeXt-B "
            "mean for each column. Panel b compares per-seed within-FOV mean 8-marker correlation across all five arms."
        ),
        params={
            "seeds per arm": 3,
            "markers": ", ".join(MARKERS),
            "within-FOV min cells": 4,
            "heatmap range": "-0.10 to +0.10 (house diverging reversed: red negative, blue positive; 3 decimals)",
            "Plain ConvNeXt-B (mean 8 / within-FOV)": f"{arms['Plain ConvNeXt-B']['mean8'].mean():.4f} / {arms['Plain ConvNeXt-B']['wf_mean8'].mean():.4f}",
            "Reg. ConvNeXt-B (mean 8 / within-FOV)": f"{arms['Reg. ConvNeXt-B']['mean8'].mean():.4f} / {arms['Reg. ConvNeXt-B']['wf_mean8'].mean():.4f}",
        },
        panels={
            "a": {
                "legend": (
                    "Change in 3-seed mean held-out Pearson correlation relative to Plain ConvNeXt-B across eight single "
                    "markers and within-FOV mean 8-marker correlation for four interventions. Positive values (blue) "
                    "indicate gains over Plain ConvNeXt-B; negative values (red) indicate losses."
                ),
                "why": (
                    "A signed diverging heatmap with cell values displays the 4-by-9 method-by-marker trade-off "
                    "at once, whereas separate grouped bars across nine metrics would clutter the axis."
                ),
            },
            "b": {
                "legend": (
                    "Within-FOV demeaned mean Pearson correlation across the eight single markers (n = 3 matched "
                    "seeds per arm). Bars show the mean ± s.d. and open circles individual seeds. Two-sided paired "
                    "t-tests against Plain ConvNeXt-B with Holm adjustment (k = 4); *P < 0.05, ns, not significant."
                ),
                "why": (
                    "Within-FOV correlation removes additive per-FOV background offsets; bars with individual seed rings "
                    "show replicate dispersion and paired hypothesis tests directly."
                ),
            },
        },
        arrangement=(
            "Panel a breaks down per-marker gains and penalties relative to Plain ConvNeXt-B, whereas panel b "
            "reports the absolute replicate distribution of offset-free within-FOV mean correlation across all five arms."
        ),
    )
    print("DELIVERED BOTH FIGURES TO:", OUT)


if __name__ == "__main__":
    main()
