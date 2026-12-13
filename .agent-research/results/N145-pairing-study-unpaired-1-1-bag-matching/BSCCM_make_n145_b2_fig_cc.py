"""Origin: cc (Claude Code, 2026-12-13) - N145 Scenario B2 publication figure (S-BIAD452 cross-aliquot composition matching).
Purpose: Deliver BSCCM_N145_sbiad452_composition to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ with:
  - Panel a: Cross-donor macro Pearson r across K=1, 4, 16, 64 unpaired aliquots, K=16+1%/5% anchors, and Paired LODO (n=3 donors).
  - Panel b: Unseen-donor Pearson r across key lineage markers (CD15, CD3, CD14, CD19, CD56) comparing K=1, K=16, K=16+5% anchor, and Paired.
  - Panel c: 5-lineage confusion matrix for unpaired K=16 + 5% paired anchor (summed over all 3 held-out donors).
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

PD_CSV = RES / "BSCCM_n145_b2_per_donor.csv"
SUM_CSV = RES / "BSCCM_n145_b2_summary.csv"
CM_CSV = RES / "BSCCM_n145_b2_cm5.csv"
LIN5 = ["T", "B", "NK", "Mono", "Neutro"]


def main():
    df_d = pd.read_csv(PD_CSV)
    df_s = pd.read_csv(SUM_CSV).set_index("arm")
    df_cm = pd.read_csv(CM_CSV)

    arms = ["k1", "k4", "k16", "k64", "k16_a1", "k16_a5", "paired"]
    arm_labels = ["K=1", "K=4", "K=16", "K=64", "K=16+1%", "K=16+5%", "Paired"]
    groups_r = [df_d[df_d["arm"] == a]["macro_r"].to_numpy(dtype=float) for a in arms]
    cols_a = pfig.colors(arm_labels, baseline=["Paired"], primary="K=16+5%", root=ROOT, persist=False)

    # Panel b: per-marker grouped bars
    bar_arms = ["k1", "k16", "k16_a5", "paired"]
    bar_labels = ["K=1 (unpaired)", "K=16 (unpaired)", "K=16 + 5% anc.", "Paired LODO"]
    cols_b = pfig.colors(bar_labels, baseline=["Paired LODO"], primary="K=16 (unpaired)", root=ROOT, persist=False)
    markers = ["r_CD15", "r_CD3", "r_CD14", "r_CD19", "r_CD56"]
    mk_disp = ["CD15", "CD3", "CD14", "CD19", "CD56"]

    # Panel c: K=16+5% 5-lineage confusion matrix
    sub_cm = df_cm[df_cm["arm"] == "k16_a5"]
    M = np.zeros((5, 5), dtype=float)
    for i, t in enumerate(LIN5):
        for j, p in enumerate(LIN5):
            v = sub_cm[(sub_cm["true"] == t) & (sub_cm["pred"] == p)]["row_pct"]
            M[i, j] = float(v.iloc[0]) if len(v) else np.nan

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=88, slide_mm="full", width_ratios=(1.15, 1.15, 1.0))

        pfig.bar(ax0, groups_r, cols_a, names=arm_labels, err="sd")
        ax0.axhline(float(df_s.loc["paired", "macro_r"]), ls="--", lw=0.9, color="#666666")
        ax0.set(ylabel="Unseen-donor macro Pearson r", ylim=(0.0, 0.96))
        ax0.tick_params(axis="x", labelrotation=22)
        pfig.stats_vs_ref(ax0, "K=1", paired=True)

        x = np.arange(len(markers))
        bw = 0.19
        for bi, (ba, bl) in enumerate(zip(bar_arms, bar_labels)):
            vals = [float(df_s.loc[ba, m]) for m in markers]
            offs = (bi - 1.5) * bw
            ax1.bar(x + offs, vals, width=bw, color=cols_b[bi], edgecolor="black", linewidth=0.5, label=bl)
        ax1.axhline(0.0, color="black", linewidth=0.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(mk_disp)
        ax1.set(ylabel="Unseen-donor Pearson r", ylim=(-0.05, 1.02))
        ax1.legend(frameon=False, loc="upper right")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        pfig.heatmap(
            ax2,
            M,
            LIN5,
            LIN5,
            cmap=pfig.cmap("house", kind="seq"),
            vmin=0.0,
            vmax=100.0,
            label="Row %",
            values="{:.1f}",
        )
        ax2.set(xlabel="Predicted (K=16 + 5% anchor)", ylabel="True gated lineage")
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N145_sbiad452_composition"),
        venue="nature",
        fig_no="12",
        source=[str(PD_CSV.relative_to(ROOT)), str(SUM_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Cross-aliquot composition variation rescues unseen-donor marker prediction from disjoint cells and reaches 94.6% of paired LODO with 5% anchors.",
        claim=(
            "Under disjoint training images and fluorescence on S-BIAD452 LODO (n = 3 held-out donors), single constant-composition "
            "distribution matching fails (K = 1: macro r = 0.2002, bal_acc5 = 0.2800), whereas Dirichlet composition variation across "
            "K = 16 unpaired aliquots lifts macro r to 0.4697 (CD15 = 0.715, CD3 = 0.751, CD19 = 0.430), and adding 1% or 5% paired "
            "anchors recovers 0.6330 (91.1%) and 0.6578 (94.6% of full paired LODO 0.6951)."
        ),
        method=(
            "Training donors of S-BIAD452 were split 50/50 into disjoint image (A) and fluorescence (B) subsets after holding out 0%, 1%, "
            "or 5% paired anchors (and zero access to held-out donor images or labels). Composition-varied pseudo-aliquots (K in {1, 4, 16, 64}, "
            "Dirichlet alpha = 0.5 over training-donor gates) were matched via bag-mean plus 1-D Wasserstein-2 loss across 15 epochs of ConvNeXt-B."
        ),
        params={
            "K=1 unpaired (disjoint)": f"macro r={df_s.loc['k1', 'macro_r']:.4f}, bal_acc5={df_s.loc['k1', 'bal_acc5']:.4f}",
            "K=16 unpaired (0% paired)": f"macro r={df_s.loc['k16', 'macro_r']:.4f}, bal_acc5={df_s.loc['k16', 'bal_acc5']:.4f}",
            "K=16 + 1% / 5% anchors": f"macro r={df_s.loc['k16_a1', 'macro_r']:.4f} / {df_s.loc['k16_a5', 'macro_r']:.4f} (vs Paired {df_s.loc['paired', 'macro_r']:.4f})",
        },
        panels={
            "a": {
                "legend": "Unseen-donor 9-marker macro Pearson r across pairing regimes (mean +/- s.d., open circles n = 3 held-out S-BIAD452 donors). Dashed line shows full Paired LODO.",
                "why": "Demonstrates identifiability recovery from composition variation across unpaired aliquots and rapid convergence with tiny paired anchor fractions.",
            },
            "b": {
                "legend": "Unseen-donor Pearson r across five lineage-defining surface markers for K=1, K=16 unpaired, K=16 + 5% anchor, and full Paired LODO (mean across n = 3 donors).",
                "why": "Shows unpaired composition matching already recovers CD15, CD3, and CD19 morphology before anchors close Mono CD14 and NK CD56.",
            },
            "c": {
                "legend": "Summed 5-lineage confusion matrix across n = 3 held-out S-BIAD452 donors for K=16 + 5% paired anchor (row-normalised to 100%).",
                "why": "Verifies strong cross-donor classification structure (bal_acc5 = 0.6312, mean_rec5 = 63.1%) using mostly unpaired cells.",
            },
        },
        arrangement="Panel a compares macro r across pairing regimes, panel b resolves five key lineage markers, and panel c displays the resulting 5-lineage confusion matrix.",
    )
    print("DELIVERED N145 B2 FIGURE TO:", OUT / "BSCCM_N145_sbiad452_composition")


if __name__ == "__main__":
    main()
