"""Origin: cc (Claude Code, 2026-12-11) - Publication figure for N142 uncensored calibrated lineage heads.
Purpose: Deliver BSCCM_N142_lineage_calibration to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Raw inductive 6x6 normalized confusion difference (n142a_ens3 [lin] minus n137a_ens3 [reg])
    showing B (+0.063), NK (+0.065), and Baso/pDC (+0.071) recall gains with no Neutro/T collapse.
  - Panel b: Raw inductive 6-lineage balanced accuracy (zero test Z-scoring) across paired 3-seed arms.
  - Panel c: Held-out Draw-1 (b01) 15-pair AUROC showing N142-A resolving N140-A's b01 regression.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N142-uncensored-inductive-multi-label-vs-7-cl"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

CM_CSV = RES / "BSCCM_n142_confusion.csv"
SC_CSV = RES / "BSCCM_n142_scores.csv"
LIN_ORDER = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    cm = pd.read_csv(CM_CSV)
    sc = pd.read_csv(SC_CSV).set_index("arm")

    cm_137 = cm[(cm["arm"] == "n137a_ens3") & (cm["head"] == "reg")].pivot(index="true", columns="pred", values="recall").loc[LIN_ORDER, LIN_ORDER].to_numpy(dtype=float)
    cm_142 = cm[(cm["arm"] == "n142a_ens3") & (cm["head"] == "lin")].pivot(index="true", columns="pred", values="recall").loc[LIN_ORDER, LIN_ORDER].to_numpy(dtype=float)
    cm_diff = cm_142 - cm_137

    arm_specs = [
        ("N137-A", [f"n137a_s{s}" for s in range(3)]),
        ("N140-A lin", [f"n140a_s{s} [lin]" for s in range(3)]),
        ("N142-A reg", [f"n142a_s{s}" for s in range(3)]),
        ("N142-A lin", [f"n142a_s{s} [lin]" for s in range(3)]),
        ("N142-B lin", [f"n142b_s{s} [lin]" for s in range(3)]),
    ]
    arm_names = [a for a, _ in arm_specs]
    g_raw = [sc.loc[keys, "bal_raw"].to_numpy(dtype=float) for _, keys in arm_specs]
    g_b01 = [sc.loc[keys, "pair_b01"].to_numpy(dtype=float) for _, keys in arm_specs]
    cols = pfig.colors(arm_names, baseline=["N137-A"], primary="N142-A lin", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=86, slide_mm="full", width_ratios=(1.2, 1.0, 1.0))
        pfig.heatmap(
            ax0, cm_diff, LIN_ORDER, LIN_ORDER,
            cmap=pfig.cmap("house", kind="diverging").reversed(), vmin=-0.16, vmax=0.16,
            label="Delta raw recall (N142-A minus N137-A)", values="{:+.3f}",
        )
        ax0.set(xlabel="Predicted lineage", ylabel="True single-stain lineage")
        ax0.tick_params(axis="x", labelrotation=22)

        pfig.bar(ax1, g_raw, cols, names=arm_names, err="sd")
        ax1.set(ylabel="Raw inductive balanced acc.", ylim=(0.56, 0.725))
        ax1.tick_params(axis="x", labelrotation=22)
        pfig.stats_vs_ref(ax1, "N140-A lin", paired=True)

        pfig.bar(ax2, g_b01, cols, names=arm_names, err="sd")
        ax2.set(ylabel="Draw-1 (b01) 15-pair AUROC", ylim=(0.895, 0.946))
        ax2.tick_params(axis="x", labelrotation=22)
        pfig.stats_vs_ref(ax2, "N137-A", paired=True)
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N142_lineage_calibration"),
        venue="nature",
        fig_no="4",
        source=[str(CM_CSV.relative_to(ROOT)), str(SC_CSV.relative_to(ROOT))],
        title="Uncensored logit-adjusted multi-label calibration lifts inductive lineage classification without hurting marker regression.",
        claim=(
            "Filtering left-clamped CD3 values and training a decoupled Menon logit-adjusted multi-label lineage head "
            "(N142-A) raises raw inductive 6-lineage balanced accuracy to 0.6643 (ensemble 0.6747 versus 0.6431 N137-A "
            "and 0.6165 N140-A) and lifts Draw-1 (b01) 15-pair AUROC to 0.9263 (ensemble 0.9282; Holm P = 0.036 versus N137-A) "
            "while preserving continuous regression (mean8 0.6700)."
        ),
        method=(
            "Lineages use uncensored GMM valley gating (excluding floor-clamped negative spikes >=15%) across held-out "
            "single-antibody slides on targets_v5cx_v10.npz. Training applies decoupled pure-MSE regression "
            "(lin_reg_auc_mult = 0.0), moderated positive class weight cap (6.0), within-slide pairwise AUROC (0.25), "
            "and Menon logit adjustment (tau = 0.5) on source-draw priors. Panel a subtracts raw ensemble argmax confusion "
            "without test-batch Z-scoring. Panels b-c evaluate three matched random seeds per arm."
        ),
        params={
            "seeds per arm": 3,
            "uncensored b01 CD3 gate": "0.218 (vs -0.143 legacy; 46.7% clamped spike excluded)",
            "N142-A (mlabel)": "lineage_w=0.5, lin_la_tau=0.5, lineage_auc_w=0.25, lin_reg_auc_mult=0.0, cap=6.0",
            "N142-B (compl7)": "7-class (+Other) lin_compl_w=0.5, lin_la_tau=0.5, lineage_auc_w=0.25, reg_mult=0.0",
            "N142-A slide_ctrl": "0.0345 ensemble (lowest recorded vs 0.0402 N137-A)",
            "continuous reg preservation": "N142-A mean8=0.6700, GOAL=0.6991 (vs N137-A 0.6701/0.6990)",
        },
        panels={
            "a": {
                "legend": (
                    "Normalized 6-by-6 confusion matrix difference between raw inductive predictions of N142-A "
                    "multi-label (3-seed ensemble) and N137-A baseline (averaged over b10 and b01). Blue indicates "
                    "higher N142-A fraction; red indicates lower fraction."
                ),
                "why": (
                    "A direct confusion-difference matrix verifies that gains in B (+0.063), NK (+0.065), and "
                    "Baso/pDC (+0.071) occur without sacrificing major T (-0.001), Mono (-0.009), or Neutro (+0.002) recall."
                ),
            },
            "b": {
                "legend": (
                    "Raw inductive 6-lineage balanced accuracy without test-batch Z-score normalization across "
                    "five decoder arms (mean ± s.d., open circles individual seeds, n = 3). Two-sided paired t-tests "
                    "versus N140-A lin with Holm adjustment (k = 4); *P < 0.05; ns, not significant."
                ),
                "why": (
                    "Matched per-seed bars and points reveal that Menon logit adjustment removes test-time Z-score "
                    "dependency while keeping the decoupled reg head aligned with N137-A."
                ),
            },
            "c": {
                "legend": (
                    "Held-out Draw-1 (b01) 15-pair lineage AUROC across matched seeds (mean ± s.d., n = 3). "
                    "Two-sided paired t-tests versus N137-A with Holm adjustment (k = 4)."
                ),
                "why": (
                    "Draw-1 pair AUROC directly tests cross-draw generalization where N140-A previously stalled "
                    "and shows N142-A winning consistently across all three seeds."
                ),
            },
        },
        arrangement=(
            "Panel a resolves per-lineage confusion shifts, panel b evaluates threshold-calibrated inductive accuracy, "
            "and panel c confirms threshold-free separation in the harder Draw-1 transfer direction."
        ),
    )
    print("DELIVERED N142 FIGURE TO:", OUT / "BSCCM_N142_lineage_calibration")


if __name__ == "__main__":
    main()
