"""Origin: cc (Claude Code, 2026-12-11) - Publication figure for N140 6-lineage classification via pfig.deliver.
Purpose: Build BSCCM_N140_lineage_classification in /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: 6-by-6 normalized confusion matrix difference (n140a_ens3 [reg+lin] minus n137a_ens3 [reg]),
    showing Baso/pDC recall +0.122 and NK recall +0.056 alongside Mono/Neutro/B trade-offs.
  - Panel b: 3-seed paired 15-pair mean AUROC comparison across Control, N137-A [reg], N140-A [reg],
    N140-A [lin], N140-B [reg], and N140-B [lin].
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N140-direct-6-lineage-classification-optimiza"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

CM_CSV = RES / "BSCCM_n140_confusion.csv"
SC_CSV = RES / "BSCCM_n140_scores.csv"
LIN_ORDER = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]


def main():
    cm = pd.read_csv(CM_CSV)
    sc = pd.read_csv(SC_CSV).set_index("arm")

    cm_137 = cm[(cm["arm"] == "n137a_ens3") & (cm["head"] == "reg")].pivot(index="true", columns="pred", values="recall").loc[LIN_ORDER, LIN_ORDER].to_numpy(dtype=float)
    cm_140 = cm[(cm["arm"] == "n140a_ens3") & (cm["head"] == "reg+lin")].pivot(index="true", columns="pred", values="recall").loc[LIN_ORDER, LIN_ORDER].to_numpy(dtype=float)
    cm_diff = cm_140 - cm_137

    arm_specs = [
        ("Plain ConvNeXt-B", [f"ctrl_s{s}" for s in range(3)]),
        ("Reg. ConvNeXt-B", [f"n137a_s{s}" for s in range(3)]),
        ("Focal + AUC (reg.)", [f"n140a_s{s}" for s in range(3)]),
        ("Focal + AUC (lin.)", [f"n140a_s{s} [lin]" for s in range(3)]),
        ("+ Ext. IFC (reg.)", [f"n140b_s{s}" for s in range(3)]),
        ("+ Ext. IFC (lin.)", [f"n140b_s{s} [lin]" for s in range(3)]),
    ]
    arm_names = [a for a, _ in arm_specs]
    groups = [sc.loc[keys, "pair_mean"].to_numpy(dtype=float) for _, keys in arm_specs]
    cols = pfig.colors(arm_names, baseline=["Plain ConvNeXt-B"], primary="Focal + AUC (lin.)", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1) = pfig.figure(1, 2, height_mm=84, slide_mm="full", width_ratios=(1.1, 1.0))
        pfig.heatmap(
            ax0, cm_diff, LIN_ORDER, LIN_ORDER,
            cmap=pfig.cmap("house", kind="diverging").reversed(), vmin=-0.15, vmax=0.15,
            label="Delta confusion (Focal+AUC minus Reg. ConvNeXt-B)", values="{:+.3f}",
        )
        ax0.set(xlabel="Predicted lineage", ylabel="True single-stain lineage")
        ax0.tick_params(axis="x", labelrotation=20)

        pfig.bar(ax1, groups, cols, names=arm_names, err="sd")
        ax1.set(ylabel="Mean pairwise lineage AUROC", ylim=(0.88, 0.935))
        ax1.tick_params(axis="x", labelrotation=18)
        pfig.stats_vs_ref(ax1, "Plain ConvNeXt-B", paired=True)
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N140_lineage_classification"),
        venue="nature",
        fig_no="3",
        source=[str(CM_CSV.relative_to(ROOT)), str(SC_CSV.relative_to(ROOT))],
        title="Lineage-head supervision lifts pairwise separability and boosts basophil and NK recall.",
        claim=(
            "Adding masked class-balanced focal BCE and within-slide pairwise AUROC supervision raises "
            "3-seed mean 15-pair lineage AUROC from 0.9090 (Regularized ConvNeXt-B) and 0.9054 (Plain ConvNeXt-B) to 0.9196 "
            "(Focal + AUC lineage head, ensemble 0.9212) while increasing Baso/pDC recall by +0.122 and NK recall by +0.056."
        ),
        method=(
            "Lineages follow the held-out protocol on targets_v5cx_v10.npz: each single-antibody slide "
            "in the test draw defines true lineage positives via a two-component GMM valley (plus median "
            "plus 3 MAD guard for sparse markers). Panel a subtracts the two-draw mean normalized 6-by-6 "
            "confusion matrix of the 3-seed Regularized ConvNeXt-B ensemble from that of the Focal + slide-AUC combined reg+lin ensemble "
            "(balanced accuracy 0.6623 vs 0.6523). Panel b computes the unweighted mean AUROC across all 15 "
            "ordered lineage pairs using difference of standardized scores across 3 matched seeds per arm."
        ),
        params={
            "seeds per arm": 3,
            "lineages": ", ".join(LIN_ORDER),
            "Focal + slide AUC loss": "focal BCE weight=0.5 (gamma=1.5), pairwise AUROC=0.5 (+0.25 on reg.) over Reg. ConvNeXt-B",
            "+ External IFC addition": "S-BIAD452 245,933 5-lineage CE (weight=0.5, regression=0.25)",
            "confusion diff range": "-0.15 to +0.15 (house diverging reversed: blue positive, red negative)",
            "slide-control leakage (Focal+AUC lin.)": "0.0370 mean |AUROC - 0.50| (vs 0.0434 14-model baseline)",
        },
        panels={
            "a": {
                "legend": (
                    "Difference in normalized 6-lineage confusion matrices (Focal + slide-AUC combined reg+lin 3-seed "
                    "ensemble minus Regularized ConvNeXt-B 3-seed ensemble, averaged over both test draws). Diagonal entries show "
                    "recall changes (Baso/pDC +0.122, NK +0.056, B -0.063); blue indicates positive delta and "
                    "red negative delta."
                ),
                "why": (
                    "A difference confusion matrix exposes both diagonal recall gains and off-diagonal error "
                    "redistribution (e.g. reduced Baso/pDC-as-Mono confusion) in one compact grid."
                ),
            },
            "b": {
                "legend": (
                    "Mean pairwise AUROC across all 15 white-blood-cell lineage pairs for six decoder configurations. "
                    "Bars show the mean ± s.d. and open circles individual seeds (n = 3 matched seeds per arm). "
                    "Two-sided paired t-tests against Plain ConvNeXt-B with Holm adjustment (k = 5); ***P < 0.001, ns, not significant."
                ),
                "why": (
                    "Three matched seeds per arm are shown as individual open rings over mean ± s.d. bars, "
                    "allowing direct paired separation of dedicated lineage heads versus continuous marker-regression heads."
                ),
            },
        },
        arrangement=(
            "Panel a details per-lineage confusion redistribution for the combined ensemble, whereas panel b "
            "quantifies threshold-free 15-pair lineage separability across individual seeds for every arm."
        ),
    )
    print("DELIVERED N140 FIGURE TO:", OUT / "BSCCM_N140_lineage_classification")


if __name__ == "__main__":
    main()
