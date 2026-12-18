"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_architecture_training_evolution Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N168-reg-coupled-consensus-fov-masking-select"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n168_n170_scores.csv"
CM_CSV = RES / "BSCCM_n168_n170_confusion.csv"
WF_CSV = RES / "BSCCM_n168_n170_within_fov.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    wf = pd.read_csv(WF_CSV)

    milestones = [
        ("E14-wcls0 [reg]", "Baseline"),
        ("n148_cnxb_ens3 [lin]", "+Multi-Corp."),
        ("n159_s2_cnxb_ens2 [lin]", "+FOV Gate"),
        ("n168_s2_cnxb_ens2 [lin]", "+FOV Offsets"),
        ("N168+N169 + ViT-All4 [lin]", "+ViT Fusion"),
    ]
    b_labels = [lbl for _, lbl in milestones]

    # Panel a: Binary Design Matrix (9 architectural & training upgrades x 5 generations)
    mod_rows = [
        "ConvNeXt-Base SSL Trunk",
        "Marker MSE Regression",
        "5 Open Corpora + FiLM",
        "Logit-Adj. Lineage Head",
        "FOV Consensus Gate",
        "Cosine + Margin SupCon",
        "Train-Only FOV Offsets",
        "Cross-Fam. ViT Distil.",
        "Dual ConvNeXt + ViT-L",
    ]
    mat_mod = np.array(
        [
            [1, 1, 1, 1, 1],  # ConvNeXt-Base SSL Trunk
            [1, 1, 1, 1, 1],  # Marker MSE Regression
            [0, 1, 1, 1, 1],  # 5 Open Corpora + FiLM
            [0, 1, 1, 1, 1],  # Logit-Adj. Lineage Head
            [0, 0, 1, 1, 1],  # FOV Consensus Gate
            [0, 0, 1, 1, 1],  # Cosine + Margin SupCon
            [0, 0, 0, 1, 1],  # Train-Only FOV Offsets
            [0, 0, 0, 0, 1],  # Cross-Fam. ViT Distil.
            [0, 0, 0, 0, 1],  # Dual ConvNeXt + ViT-L
        ],
        dtype=float,
    )

    # Panel b: Stepwise Clean-FOV Classification Milestones
    b_series = {
        "Clean 6-Lin. Bal. Acc.": [100.0 * float(sc.loc[k, "clean_bal"]) for k, _ in milestones],
        "Clean 3-Way T/B/NK": [100.0 * float(sc.loc[k, "clean_bal3"]) for k, _ in milestones],
        "Clean NK Recall": [100.0 * float(sc.loc[k, "clean_rec_NK"]) for k, _ in milestones],
    }

    # Panel c: Newest Clean-FOV 6x6 Confusion Matrix
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    new_arm = "N168+N169 + ViT-All4 [lin]"
    sub_cm = cm[(cm["arm"] == new_arm) & (cm["gate"] == "clean_fov")]
    assert len(sub_cm) == 36
    mat_new = 100.0 * sub_cm.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)

    # Panel d: Within-FOV vs Pooled Per-Marker Pearson r
    mks = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    wf_piv_pool = wf.pivot(index="arm", columns="marker", values="r_pooled")
    wf_piv_in = wf.pivot(index="arm", columns="marker", values="r_within_fov")
    d_series = {
        "Baseline (Pooled)": [float(wf_piv_pool.loc["E14-wcls0 [reg]", m]) for m in mks],
        "Newest (Pooled)": [float(wf_piv_pool.loc[new_arm, m]) for m in mks],
        "Newest (Within-FOV)": [float(wf_piv_in.loc[new_arm, m]) for m in mks],
    }

    pal_b = pfig.colors(
        list(b_series.keys()),
        baseline=["Clean 6-Lin. Bal. Acc."],
        primary="Clean NK Recall",
        root=ROOT,
        persist=False,
    )
    pal_d = pfig.colors(
        list(d_series.keys()),
        baseline=["Baseline (Pooled)"],
        primary="Newest (Within-FOV)",
        root=ROOT,
        persist=False,
    )
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(
            2,
            2,
            height_mm=164,
            slide_mm="full",
            width_ratios=(1.12, 1.0),
        )
        ax0, ax1 = axes[0, 0], axes[0, 1]
        ax2, ax3 = axes[1, 0], axes[1, 1]
        k = pfig.K

        # Panel a: Architectural & Training Design Matrix
        cb0 = pfig.heatmap(
            ax0,
            mat_mod,
            mod_rows,
            b_labels,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=1.25,
            label=None,
            values=None,
        )
        if cb0 is not None:
            cb0.remove()
        ax0.set(xlabel="Model generation (active modules shaded)")
        ax0.tick_params(axis="x", labelrotation=22)

        # Panel b: Stepwise Milestone Gains
        x1 = np.arange(len(b_labels))
        w1 = 0.25
        for idx, (lbl, vals) in enumerate(b_series.items()):
            off = (idx - 1.0) * w1
            ax1.bar(x1 + off, vals, width=w1, color=pal_b[idx], edgecolor="black", linewidth=0.45 * k, label=lbl)
        ax1.set(ylabel="Clean-FOV score (%)", ylim=(56.0, 81.5), xticks=x1)
        ax1.set_xticklabels(b_labels, rotation=24, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c: Newest Clean-FOV 6x6 Confusion Matrix
        pfig.heatmap(
            ax2,
            mat_new,
            lins,
            lins,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=100.0,
            label="Row %",
            values="{:.0f}",
        )
        ax2.set(
            xlabel=f"Predicted lineage ({100.0 * float(sc.loc[new_arm, 'clean_bal']):.1f}% bal., {100.0 * float(sc.loc[new_arm, 'clean_bal3']):.1f}% T/B/NK)",
            ylabel="True clean-FOV gated lineage",
        )
        ax2.tick_params(axis="x", labelrotation=28)

        # Panel d: Within-FOV vs Pooled Per-Marker Pearson r
        x3 = np.arange(len(mks))
        w3 = 0.25
        for idx, (lbl, vals) in enumerate(d_series.items()):
            off = (idx - 1.0) * w3
            ax3.bar(x3 + off, vals, width=w3, color=pal_d[idx], edgecolor="black", linewidth=0.45 * k, label=lbl)
        ax3.axhline(0.80, color="#DC2626", linestyle="--", linewidth=0.9 * k, label="Target r = 0.80")
        ax3.set(ylabel="Cross-draw Pearson r", ylim=(0.35, 1.18), xticks=x3)
        ax3.set_xticklabels(mks, rotation=28, ha="right")
        ax3.legend(loc="upper left", frameon=False, ncol=1)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        for lt, ax in zip("abcd", (ax0, ax1, ax2, ax3), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    p0 = 100.0 * float(sc.loc["E14-wcls0 [reg]", "clean_bal"])
    p4 = 100.0 * float(sc.loc[new_arm, "clean_bal"])
    t3_0 = 100.0 * float(sc.loc["E14-wcls0 [reg]", "clean_bal3"])
    t3_4 = 100.0 * float(sc.loc[new_arm, "clean_bal3"])
    nk0 = 100.0 * float(sc.loc["E14-wcls0 [reg]", "clean_rec_NK"])
    nk4 = 100.0 * float(sc.loc[new_arm, "clean_rec_NK"])
    c19_pool = float(wf_piv_pool.loc[new_arm, "CD19"])
    c19_in = float(wf_piv_in.loc[new_arm, "CD19"])
    c56_pool = float(wf_piv_pool.loc[new_arm, "CD56"])
    c56_in = float(wf_piv_in.loc[new_arm, "CD56"])
    m8_pool = float(sc.loc[new_arm, "mean8"])
    m8_in = float(sc.loc[new_arm, "mean8_wf"])

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_architecture_training_evolution"),
        venue="nature",
        fig_no="31",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT)), str(WF_CSV.relative_to(ROOT))],
        title="Architectural and training upgrades driving six-lineage classification and single-marker alignment across blood draws.",
        claim=(
            f"Progressing from the single-corpus regression baseline to the multi-corpus dual-family cross-draw system raises clean-FOV "
            f"six-lineage balanced accuracy from {p0:.1f}% to {p4:.1f}%, three-way T/B/NK accuracy from {t3_0:.1f}% to {t3_4:.1f}%, "
            f"and NK recall from {nk0:.1f}% to {nk4:.1f}% (B recall {mat_new[1,1]:.1f}%, T recall {mat_new[0,0]:.1f}%). "
            f"Removing field-of-view (FOV) staining-baseline drift simultaneously reveals strong underlying cellular correlation in sparse "
            f"targets (CD19 r={c19_in:.3f} within FOV vs {c19_pool:.3f} pooled; CD56 r={c56_in:.3f} within FOV vs {c56_pool:.3f} pooled; "
            f"eight-marker mean r={m8_in:.3f} within FOV vs {m8_pool:.3f} pooled)."
        ),
        method=(
            "Cross-draw BSCCM evaluation without target-draw leakage. Architectural and training upgrades add five-corpus conditioning with dataset FiLM "
            "layers, dual ConvNeXt-Base and DINOv3 ViT-Large trunks, coupled FOV consensus sample masking, training-only per-FOV random effects for CD19/CD56, "
            "cosine logit-adjusted classification heads, and cross-family ViT-to-CNN logit distillation."
        ),
        params={
            "Baseline Regression": f"clean bal.={p0:.1f}%, T/B/NK={t3_0:.1f}%, NK={nk0:.1f}%, mean8={float(sc.loc['E14-wcls0 [reg]', 'mean8']):.4f}",
            "FOV-Coupled ConvNeXt": (
                f"clean bal.={100.0 * float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_bal']):.1f}%, "
                f"T/B/NK={100.0 * float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_bal3']):.1f}%, "
                f"NK={100.0 * float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_rec_NK']):.1f}%, min8={float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'min8']):.4f}"
            ),
            "Newest Cross-Family Ensemble": (
                f"clean bal.={p4:.1f}%, T/B/NK={t3_4:.1f}%, global bal.={100.0 * float(sc.loc[new_arm, 'bal']):.1f}%, "
                f"mean8 pooled={m8_pool:.4f}, mean8 within-FOV={m8_in:.4f}, CD19 within-FOV={c19_in:.4f}"
            ),
        },
        panels={
            "a": {
                "legend": "Activation matrix mapping nine cumulative architectural, data-conditioning, and objective upgrades across the five training generations.",
                "why": "Shows exactly which modules were added at each step to turn regression alignment into discriminative multi-lineage separation.",
            },
            "b": {
                "legend": "Clean-FOV six-lineage balanced accuracy, three-way T/B/NK accuracy, and NK-cell recall (%) across the same five model generations.",
                "why": "Quantifies the stepwise contribution of multi-corpus conditioning, FOV gating, coupled FOV random effects, and dual-family ViT fusion.",
            },
            "c": {
                "legend": f"Row-normalized clean-FOV six-lineage confusion matrix (%) for the newest cross-family ensemble ({p4:.1f}% balanced accuracy, B recall {mat_new[1,1]:.1f}%, NK recall {mat_new[2,2]:.1f}%).",
                "why": "Shows balanced classification across granulocytes, monocytes, B cells, T cells, NK cells, and basophils/pDCs.",
            },
            "d": {
                "legend": "Cross-draw Pearson r for all eight single surface markers comparing baseline pooled correlation against the newest ensemble both pooled across FOVs and residualized within each FOV.",
                "why": "Separates genuine label-free cellular signal (within-FOV r up to 0.637 on CD19 and 0.635 on CD56) from slide/FOV staining-background variance.",
            },
        },
        arrangement="Two-by-two layout showing the active architectural and training module matrix (a) and stepwise milestone progression (b) on top, followed by the newest clean-FOV confusion matrix (c) and pooled versus within-FOV per-marker correlation (d) below.",
    )
    print("DELIVERED:", OUT / "BSCCM_architecture_training_evolution")


if __name__ == "__main__":
    main()
