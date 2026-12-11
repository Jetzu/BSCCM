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
    "Control": ["n110_cnxb4_plain_s0_b10", "n110_cnxb4_plain_s1_b10", "n134_ctrl_b400_s2_b10"],
    "N137-A (Reg)": ["n137a_reg_s0_b10", "n137a_reg_s1_b10", "n137a_reg_s2_b10"],
    "N134 (GAR)": ["n134_b400_wfgar_s0_b10", "n134_b400_wfgar_s1_b10", "n134_b400_wfgar_s2_b10"],
    "N136 (SlideInv)": ["n136_b400_slideinv_s0_b10", "n136_b400_slideinv_s1_b10", "n136_b400_slideinv_s2_b10"],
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
        "Control": d137.loc[["ctrl_s0", "ctrl_s1", "ctrl_s2"]],
        "N137-A (Reg)": d137.loc[["n137a_s0", "n137a_s1", "n137a_s2"]],
        "N137-B (+cMSE)": d137.loc[["n137b_s0", "n137b_s1", "n137b_s2"]],
        "N134 (GAR)": d134.loc[["n134_s0", "n134_s1", "n134_s2"]],
        "N136 (SlideInv)": d136.loc[["n136_s0", "n136_s1", "n136_s2"]],
    }
    return arms


def main():
    curves, ep_csv = load_epoch_curves()
    arms = load_seed_tables()

    arm_names = ["Control", "N137-A (Reg)", "N137-B (+cMSE)", "N134 (GAR)", "N136 (SlideInv)"]
    short_names = ["Control", "N137-A", "N137-B", "N134", "N136"]
    cols_map = dict(zip(
        arm_names,
        pfig.colors(arm_names, baseline=["Control"], primary="N137-A (Reg)", root=ROOT, persist=False),
    ))
    bar_cols = [cols_map[k] for k in arm_names]

    curve_order = ["Control", "N137-A (Reg)", "N134 (GAR)", "N136 (SlideInv)"]
    offsets = {"Control": -0.09, "N137-A (Reg)": -0.03, "N134 (GAR)": 0.03, "N136 (SlideInv)": 0.09}
    epochs = np.arange(1, 11, dtype=float)

    def build_fig1():
        fig, (ax0, ax1) = pfig.figure(1, 2, height_mm=72, slide_mm="full", width_ratios=(1.15, 1.0))
        for name in curve_order:
            mat = curves[name]
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1)
            short = name.split(" ")[0]
            pfig.line(ax0, epochs + offsets[name], mu, cols_map[name], label=short, err=sd)
        ax0.set(xlabel="Training epoch", ylabel="Held-out HLA-DR Pearson r (b10)",
                xlim=(0.5, 10.5), xticks=np.arange(1, 11, 1), ylim=(0.30, 0.58))
        ax0.legend(frameon=False, loc="lower right", ncols=2, handlelength=1.4)

        goal_groups = [arms[k]["GOAL"].to_numpy(dtype=float) for k in arm_names]
        pfig.bar(ax1, goal_groups, bar_cols, names=short_names, err="sd")
        ax1.set(ylabel="Common-11 GOAL Pearson r", ylim=(0.64, 0.725))
        pfig.stats_vs_ref(ax1, "Control", paired=True)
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
        title="Stochastic depth and LED dropout halt late-epoch overfitting and raise ConvNeXt-B400 correlation.",
        claim=(
            "Adding ConvNeXt stochastic depth (0.3), training-time SSL-presence LED dropout (0.2), "
            "flat-field cross-slide FFT (radius 2), gentle multi-slide CORAL (0.02), and weight EMA (0.995) "
            "eliminates the epoch 6–10 HLA-DR overfitting drop and raises 3-seed mean common-11 GOAL "
            "from 0.6888 to 0.6937 (single-seed maximum 0.6989)."
        ),
        method=(
            "All five arms fine-tuned the identical 400-epoch in-domain ConvNeXt-Base SIGReg encoders "
            "(n110_ssl_cnxb_400_ex0 for b10; ex1 for b01) for 10 epochs (batch size 256, learning rate 5e-4, "
            "w_cls 0.5 on b10 and 0.0 on b01) across three matched seeds (0, 1, 2) on targets_v5cx_v10.npz. "
            "Panel a extracts per-epoch held-out b10 single:HLA-DR Pearson r from each run result.json. "
            "Panel b aggregates final-epoch common-11 GOAL Pearson r (mean of b10 and b01) from the "
            "pre-registered N134, N136, and N137 scoring scripts."
        ),
        params={
            "backbone": "ConvNeXt-Base (400-epoch SIGReg SSL, 89M parameters)",
            "seeds per arm": 3,
            "epochs": 10,
            "learning rate": 5e-4,
            "N137-A settings": "timm_drop_path=0.3, led_drop=0.2, fft_mix=0.5, fft_rad=2, slide_coral=0.02, ema=0.995",
            "N137-B addition": "fov_batch=32, wf_gar=0.30, wf_cos=0.0",
            "N134 settings": "fov_batch=16, wf_gar=0.60, wf_cos=0.50, ema=0.995",
            "N136 settings": "slide_coral=0.10, fft_mix=0.5, fft_rad=12, ht_tail=4, ema=0.995",
        },
        panels={
            "a": {
                "legend": (
                    "Held-out b10 HLA-DR Pearson correlation across epochs 1–10 for four ConvNeXt-B400 recipes. "
                    "Points show the mean and error bars the s.d. over n = 3 independent seeds. "
                    "Control and N136 peak at epochs 5–7 and decline by epoch 10, whereas N137-A and N134 remain stable."
                ),
                "why": (
                    "A final-epoch bar chart conceals the non-monotonic epoch 6–10 collapse in Control and N136; "
                    "epoch-resolved curves with seed s.d. error bars display the overfitting trajectory directly."
                ),
            },
            "b": {
                "legend": (
                    "Final-epoch common-11 GOAL Pearson correlation (mean of b10 and b01) across five arms. "
                    "Bars show the mean ± s.d. and open circles individual seeds (n = 3 matched seeds per arm). "
                    "Two-sided paired t-tests against Control with Holm adjustment (k = 4); *P < 0.05, **P < 0.01, ns, not significant."
                ),
                "why": (
                    "Three matched seeds per arm are too few for a density estimate; bars with open-circle seed "
                    "points and paired significance tests show every replicate alongside the mean and s.d."
                ),
            },
        },
        arrangement=(
            "Panel a reveals the temporal overfitting mechanism across training epochs, whereas panel b "
            "summarizes the final two-direction cross-draw GOAL outcome across all five arms; no values repeat."
        ),
    )

    delta_arms = ["N137-A (Reg)", "N137-B (+cMSE)", "N134 (GAR)", "N136 (SlideInv)"]
    delta_rows = ["N137-A", "N137-B", "N134", "N136"]
    hm_cols = MARKERS + ["wf_mean8"]
    hm_col_labels = MARKERS + ["wf-Mean8"]

    ctrl_means = np.array([arms["Control"][c].mean() for c in hm_cols], dtype=float)
    delta_mat = np.zeros((len(delta_arms), len(hm_cols)), dtype=float)
    for i, a_name in enumerate(delta_arms):
        arm_means = np.array([arms[a_name][c].mean() for c in hm_cols], dtype=float)
        delta_mat[i] = arm_means - ctrl_means

    def build_fig2():
        fig, (ax0, ax1) = pfig.figure(2, 1, height_mm=124, slide_mm="full", height_ratios=(1.0, 1.0))
        pfig.heatmap(
            ax0, delta_mat, delta_rows, hm_col_labels,
            cmap=pfig.cmap("house", kind="diverging").reversed(), vmin=-0.10, vmax=0.10,
            label="Delta Pearson r vs Control", values="{:+.3f}",
        )
        ax0.tick_params(axis="x", labelrotation=0)
        for lbl in ax0.get_xticklabels():
            lbl.set_ha("center")

        wf_groups = [arms[k]["wf_mean8"].to_numpy(dtype=float) for k in arm_names]
        pfig.bar(ax1, wf_groups, bar_cols, names=short_names, err="sd")
        ax1.set(ylabel="Within-FOV mean8 Pearson r", ylim=(0.65, 0.745))
        pfig.stats_vs_ref(ax1, "Control", paired=True)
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
            "Relative to the 3-seed plain ConvNeXt-B400 control, N137-A improves six of eight single markers "
            "(CD56 +0.017, HLA-DR +0.016, CD45 +0.009, CD3 +0.006) and raises within-FOV mean8 from 0.7022 "
            "to 0.7122, whereas both FOV-batched arms (N134, N137-B) sharply reduce rare-positive CD123 "
            "(-0.087 and -0.093) even when cosine normalization is removed."
        ),
        method=(
            "Per-marker held-out Pearson correlations (mean of b10 and b01) and within-FOV demeaned "
            "correlations (FOVs with at least four measured cells) were averaged across three matched seeds "
            "(0, 1, 2) per arm from N134, N136, and N137 score tables. Panel a subtracts the 3-seed Control "
            "mean for each column. Panel b compares per-seed within-FOV mean8 across all five arms."
        ),
        params={
            "seeds per arm": 3,
            "markers": ", ".join(MARKERS),
            "within-FOV min cells": 4,
            "heatmap range": "-0.10 to +0.10 (house diverging reversed: red negative, blue positive; 3 decimals)",
            "Control mean8 / wf_mean8": f"{arms['Control']['mean8'].mean():.4f} / {arms['Control']['wf_mean8'].mean():.4f}",
            "N137-A mean8 / wf_mean8": f"{arms['N137-A (Reg)']['mean8'].mean():.4f} / {arms['N137-A (Reg)']['wf_mean8'].mean():.4f}",
        },
        panels={
            "a": {
                "legend": (
                    "Change in 3-seed mean held-out Pearson correlation relative to Control across eight single "
                    "markers and within-FOV mean8 (wf-Mean8) for four interventions. Positive values (blue) "
                    "indicate gains over Control; negative values (red) indicate losses."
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
                    "t-tests against Control with Holm adjustment (k = 4); *P < 0.05, ns, not significant."
                ),
                "why": (
                    "Within-FOV mean8 removes additive per-FOV background offsets; bars with individual seed rings "
                    "show replicate dispersion and paired hypothesis tests directly."
                ),
            },
        },
        arrangement=(
            "Panel a breaks down per-marker gains and penalties relative to Control, whereas panel b "
            "reports the absolute replicate distribution of offset-free within-FOV mean8 across all five arms."
        ),
    )
    print("DELIVERED BOTH FIGURES TO:", OUT)


if __name__ == "__main__":
    main()
