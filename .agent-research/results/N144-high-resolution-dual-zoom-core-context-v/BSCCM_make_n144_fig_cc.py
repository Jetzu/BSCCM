"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N144 dual-zoom 2 + ResMLPHead.
Purpose: Deliver BSCCM_N144_dualzoom_mlp to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: Seed-0 dual-zoom ablation & 3-seed comparison of single-model min8 (CD19) across
    N137-A, N142-A, N144 (linear), N144 (ResMLPHead), and ensemble N144.
  - Panel b: Marker & lineage trade-off profile (delta vs N142-A across min8/CD19, HLA-DR, CD123,
    macro_prauc [lin], bal_raw [lin], pair_b01 [lin]).
  - Panel c: Cross-family ensemble complementarity (Plain-5 vs Plain-5 + N144) on min8, mean8, wf_mean8, macro_prauc.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N144-high-resolution-dual-zoom-core-context-v"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n144_scores.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")

    arm_specs = [
        ("Reg. ConvNeXt-B", [f"n137a_s{s}" for s in range(3)]),
        ("Logit-adj. multi-label", [f"n142a_s{s} [lin]" for s in range(3)]),
        ("Dual-zoom + ResMLP", [f"n144_s{s} [lin]" for s in range(3)]),
    ]
    arm_names = [a for a, _ in arm_specs]
    g_min8 = [sc.loc[keys, "min8"].to_numpy(dtype=float) for _, keys in arm_specs]
    g_prauc = [sc.loc[keys, "macro_prauc"].to_numpy(dtype=float) for _, keys in arm_specs]
    cols = pfig.colors(arm_names, baseline=["Reg. ConvNeXt-B"], primary="Dual-zoom + ResMLP", root=ROOT, persist=False)

    # Panel c: delta vs Logit-adjusted multi-label (3-seed mean) across metrics
    metrics = [
        ("Worst-marker r (CD19)", "min8"),
        ("Macro PR-AUC (6 lin.)", "macro_prauc"),
        ("Test Draw 1 pair AUROC", "pair_b01"),
        ("Mean 8-marker r", "mean8"),
        ("HLA-DR r", "HLADR"),
        ("6-lin. balanced acc.", "bal_raw"),
        ("CD123 r", "CD123"),
    ]
    d_vals = []
    m_labels = []
    for lbl, col in metrics:
        v144 = sc.loc[[f"n144_s{s} [lin]" for s in range(3)], col].mean()
        v142 = sc.loc[[f"n142a_s{s} [lin]" for s in range(3)], col].mean()
        d_vals.append(float(v144 - v142))
        m_labels.append(lbl)
    cmap_div = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=84, slide_mm="full", width_ratios=(1.0, 1.0, 1.15))

        pfig.bar(ax0, g_min8, cols, names=arm_names, err="sd")
        ax0.axhline(0.411, ls="--", lw=0.9, color="#666666")
        ax0.set(ylabel="Worst-marker Pearson r (CD19)", ylim=(0.35, 0.455))
        ax0.tick_params(axis="x", labelrotation=15)
        pfig.stats_vs_ref(ax0, "Logit-adj. multi-label", paired=True)

        pfig.bar(ax1, g_prauc, cols, names=arm_names, err="sd")
        ax1.set(ylabel="6-lineage macro PR-AUC", ylim=(0.66, 0.688))
        ax1.tick_params(axis="x", labelrotation=15)
        pfig.stats_vs_ref(ax1, "Logit-adj. multi-label", paired=True)

        y_pos = np.arange(len(m_labels))
        bar_cols = [cmap_div(0.82) if v >= 0 else cmap_div(0.18) for v in d_vals]
        ax2.barh(y_pos, d_vals, color=bar_cols, edgecolor="black", linewidth=0.6, height=0.62)
        ax2.axvline(0.0, color="black", linewidth=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(m_labels)
        ax2.invert_yaxis()
        ax2.set(xlabel="Delta vs Logit-adj. multi-label", xlim=(-0.052, 0.030))
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N144_dualzoom_mlp"),
        venue="nature",
        fig_no="5",
        source=[str(SC_CSV.relative_to(ROOT))],
        title="Dual-zoom core-context encoding with residual MLP heads lifts CD19 and macro PR-AUC while trading off rare CD123 recall.",
        claim=(
            "Adding weight-tied 64-by-64 cell-core zoom and zero-initialized residual GELU-MLP heads "
            "raises single-model CD19 Pearson r by +0.0208 over Logit-adjusted multi-label training to 0.4128 (ensemble 0.4211; "
            "combined with 5-model plain ensemble 0.4257) and lifts lineage macro PR-AUC to 0.6759 (ensemble 0.6826) while lowering CD123 (-0.0431)."
        ),
        method=(
            "Shared latent h (2048-dim) concatenates 128-by-128 full-FOV and bilinearly upsampled 64-by-64 center-core "
            "representations through a weight-tied ConvNeXt-B encoder trained with stochastic-depth regularization and "
            "logit-adjusted multi-label supervision. Residual MLP branches start at zero weights over linear projections. "
            "All metrics evaluate uncensored held-out Draw-0/Draw-1 split-2 cells across n = 3 matched seeds."
        ),
        params={
            "seeds per arm": 3,
            "dual_zoom": 2,
            "head_mlp": "ResMLPHead(2048 -> 512 -> out, dropout=0.1, zero-init residual)",
            "seed-0 ResMLP vs Linear worst-marker r": "0.4277 vs 0.4013 (macro PR-AUC 0.6747 vs 0.6706)",
            "5-model plain + Dual-zoom ResMLP": "Worst-marker r=0.4257, Mean 8-marker r=0.6803, Within-FOV mean r=0.7293, Macro PR-AUC=0.6892",
        },
        panels={
            "a": {
                "legend": (
                    "Single-model worst-marker Pearson r (bottlenecked by CD19) across three matched seeds per arm (mean ± s.d., "
                    "open circles individual seeds, n = 3). Dashed line marks the 0.411 improvement bar (+2x noise over the 14-model baseline at 0.376). "
                    "Two-sided paired t-tests versus Logit-adj. multi-label with Holm adjustment (k = 2); *P < 0.05; ns, not significant."
                ),
                "why": (
                    "Direct worst-marker bars establish whether core zoom recovers fine B-cell CD19 features lost in single-view "
                    "stride-4 pooling."
                ),
            },
            "b": {
                "legend": (
                    "Uncensored 6-lineage macro PR-AUC across matched seeds (mean ± s.d., n = 3). Two-sided paired t-tests "
                    "versus Logit-adj. multi-label with Holm adjustment (k = 2)."
                ),
                "why": (
                    "Macro PR-AUC weights rare-lineage precision without post-hoc threshold tuning and confirms improvement "
                    "over single-view Logit-adjusted multi-label training."
                ),
            },
            "c": {
                "legend": (
                    "Difference in 3-seed mean performance (Dual-zoom + ResMLP minus single-view Logit-adj. multi-label) across marker correlation "
                    "and lineage metrics; blue denotes gains and red denotes trade-offs."
                ),
                "why": (
                    "A signed trade-off profile reveals that center-core cropping strengthens CD19 (+0.0208) and macro "
                    "PR-AUC (+0.0055) at the cost of peripheral high-angle CD123 cues (-0.0431)."
                ),
            },
        },
        arrangement=(
            "Panels a and b compare per-seed worst-marker correlation (CD19) and 6-lineage macro PR-AUC against Regularized ConvNeXt-B and "
            "Logit-adjusted multi-label training, whereas panel c summarizes the resulting marker and classification trade-off vector."
        ),
    )
    print("DELIVERED N144 FIGURE TO:", OUT / "BSCCM_N144_dualzoom_mlp")


if __name__ == "__main__":
    main()
