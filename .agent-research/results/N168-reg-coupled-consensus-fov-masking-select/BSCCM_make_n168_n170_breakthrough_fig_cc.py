"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_cls_token_and_fov_coupled_breakthrough Nature figure (Fig. 42, zero internal IDs)."""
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
CEIL_CSV = ROOT / ".agent-research/results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_per_marker_ceiling_cc.csv"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n168_n170_scores.csv"
CM_CSV = RES / "BSCCM_n168_n170_confusion.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    ceil_df = pd.read_csv(CEIL_CSV).set_index("target")

    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    # Panel a: 6x6 clean-FOV confusion matrix for ConvNeXt + CLS-Token ViT
    cm_arm = "N159 + N170 (Conv+ViTtok) [lin]"
    sub_cm = cm[(cm["arm"] == cm_arm) & (cm["gate"] == "clean_fov")]
    assert len(sub_cm) == 36, f"Expected 36 confusion cells, got {len(sub_cm)}"
    mat_a = 100.0 * sub_cm.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)

    # Panel b: Clean-FOV classification metrics across 4 key model families/upgrades
    arms_b = [
        ("n161_s2_sbl_ens2 [lin]", "Avg-Pool ViT-Large"),
        ("n170_s2_sbl_tok_ens2 [lin]", "CLS-Token ViT-Large"),
        ("n168_s2_cnxb_ens2 [lin]", "FOV-Coupled ConvNeXt"),
        ("N159 + N170 (Conv+ViTtok) [lin]", "ConvNeXt + CLS-Token ViT"),
    ]
    mets_b = [
        ("clean_bal", "6-Lin. Bal. Acc."),
        ("clean_bal3", "T/B/NK 3-Way"),
        ("clean_rec_B", "B-Cell Recall"),
        ("clean_macro_prauc", "Macro PR-AUC"),
    ]
    vals_b = {lbl: [float(sc.loc[k, col]) for col, _ in mets_b] for k, lbl in arms_b}

    # Panel c: 8-marker pooled r, within-FOV r, and primary reliability ceiling
    mk_order = [
        ("CD19", "CD19", "CD19_wf", "single:CD19"),
        ("HLADR", "HLA-DR", "HLADR_wf", "single:HLA-DR"),
        ("CD56", "CD56", "CD56_wf", "single:CD56"),
        ("CD123", "CD123", "CD123_wf", "single:CD123"),
        ("CD45", "CD45", None, "single:CD45"),
        ("CD3", "CD3", None, "single:CD3"),
        ("CD14", "CD14", None, "single:CD14"),
        ("CD16", "CD16", None, "single:CD16"),
    ]
    wf_csv = RES / "BSCCM_n168_n170_within_fov.csv"
    wf_df = pd.read_csv(wf_csv)
    ens_arm = "CrossFam-N168-N170 + Cleanet HLADR"
    wf_sub = wf_df[wf_df["arm"] == ens_arm].set_index("marker")
    mk_lbls = [lbl for _, lbl, _, _ in mk_order]
    r_pooled = [float(wf_sub.loc[lbl, "r_pooled"]) for _, lbl, _, _ in mk_order]
    r_within = [float(wf_sub.loc[lbl, "r_within_fov"]) for _, lbl, _, _ in mk_order]
    r_ceil = [float(ceil_df.loc[tgt, "rmax_mean_primary"]) for _, _, _, tgt in mk_order]

    pal_b = pfig.colors(
        [lbl for _, lbl in arms_b],
        baseline=["Avg-Pool ViT-Large"],
        primary="ConvNeXt + CLS-Token ViT",
        root=ROOT,
        persist=False,
    )
    series_c = ["Pooled Cross-Draw r", "Within-FOV r", "Label Reliability Ceiling"]
    pal_c = pfig.colors(
        series_c,
        baseline=["Pooled Cross-Draw r"],
        primary="Within-FOV r",
        root=ROOT,
        persist=False,
    )
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(
            1, 3, height_mm=96, slide_mm="full", width_ratios=(1.05, 1.18, 1.25)
        )

        # Panel a: heatmap
        pfig.heatmap(
            ax0,
            mat_a,
            lins,
            lins,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=100.0,
            label="Row %",
            values="{:.0f}",
        )
        ax0.set_xlabel("Predicted lineage")
        ax0.set_ylabel("True clean-FOV gated lineage")
        ax0.tick_params(axis="x", labelrotation=28)

        # Panel b: bars
        x1 = np.arange(len(mets_b))
        w1 = 0.19
        for idx, (_, lbl) in enumerate(arms_b):
            off = (idx - 1.5) * w1
            ax1.bar(
                x1 + off,
                vals_b[lbl],
                width=w1,
                color=pal_b[idx],
                edgecolor="black",
                linewidth=0.4 * pfig.K,
                label=lbl,
            )
        ax1.set(ylabel="Clean-FOV score", ylim=(0.56, 0.87), xticks=x1)
        ax1.set_xticklabels([ml for _, ml in mets_b], rotation=24, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c: 8-marker pooled vs within-FOV vs label ceiling
        x2 = np.arange(len(mk_lbls))
        w2 = 0.25
        for idx, (slbl, vals) in enumerate(
            [
                (series_c[0], r_pooled),
                (series_c[1], r_within),
                (series_c[2], r_ceil),
            ]
        ):
            off = (idx - 1.0) * w2
            ax2.bar(
                x2 + off,
                vals,
                width=w2,
                color=pal_c[idx],
                edgecolor="black",
                linewidth=0.4 * pfig.K,
                label=slbl,
            )
        ax2.axhline(0.80, color="black", linestyle="--", linewidth=0.7 * pfig.K)
        ax2.set(ylabel="Cross-draw Pearson r", ylim=(0.35, 1.20), xticks=x2)
        ax2.set_xticklabels(mk_lbls, rotation=26, ha="right")
        ax2.legend(loc="upper left", frameon=False, ncol=1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    vit_b3 = float(sc.loc["n161_s2_sbl_ens2 [lin]", "clean_bal3"]) * 100.0
    tok_b3 = float(sc.loc["n170_s2_sbl_tok_ens2 [lin]", "clean_bal3"]) * 100.0
    tok_cb = float(sc.loc["n170_s2_sbl_tok_ens2 [lin]", "clean_bal"]) * 100.0
    vit_cb = float(sc.loc["n161_s2_sbl_ens2 [lin]", "clean_bal"]) * 100.0
    mix_b3 = float(sc.loc["N159 + N170 (Conv+ViTtok) [lin]", "clean_bal3"]) * 100.0
    mix_cb = float(sc.loc["N159 + N170 (Conv+ViTtok) [lin]", "clean_bal"]) * 100.0
    mix_b_rec = mat_a[1, 1]
    mix_nk_rec = mat_a[2, 2]
    mix_t_rec = mat_a[0, 0]
    fov_min = float(sc.loc["n168_s2_cnxb_ens2 [lin]", "min8"])
    fov_hla = float(sc.loc["n168_s2_cnxb_ens2 [lin]", "HLADR"])
    ens_hla = float(sc.loc[ens_arm, "HLADR"])
    ens_cd19_p = r_pooled[0]
    ens_cd19_w = r_within[0]
    ens_cd56_p = r_pooled[2]
    ens_cd56_w = r_within[2]

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_cls_token_and_fov_coupled_breakthrough"),
        venue="nature",
        fig_no="42",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT)), str(wf_csv.relative_to(ROOT)), str(CEIL_CSV.relative_to(ROOT))],
        title="DINOv3 CLS-token pooling and FOV-coupled regression advance lymphocyte classification while revealing marker reliability ceilings.",
        claim=(
            f"Switching the pretrained hematology Vision Transformer from average background-patch pooling to native CLS-token pooling "
            f"lifts clean-FOV six-lineage balanced accuracy from {vit_cb:.1f}% to {tok_cb:.1f}% (T/B/NK {vit_b3:.1f}% to {tok_b3:.1f}%), "
            f"and blending it with multi-corpus ConvNeXt reaches record {mix_b3:.1f}% three-way T/B/NK accuracy "
            f"(6-way {mix_cb:.1f}%, B recall {mix_b_rec:.1f}%, NK recall {mix_nk_rec:.1f}%, T recall {mix_t_rec:.1f}%). "
            f"Meanwhile, coupling ConvNeXt continuous regression to FOV consensus masking and random effects raises single-model worst-marker "
            f"correlation to {fov_min:.4f} (HLA-DR {fov_hla:.4f}; full ensemble HLA-DR {ens_hla:.4f}), while within-FOV evaluation shows "
            f"CD19 ({ens_cd19_w:.3f} vs {ens_cd19_p:.3f} pooled) and CD56 ({ens_cd56_w:.3f} vs {ens_cd56_p:.3f}) remain bounded by unstained FOV label ceilings (<0.80)."
        ),
        method=(
            "Strictly inductive cross-draw BSCCM evaluation combining ConvNeXt-Base and DINOv3 ViT-Large encoders trained without target-draw leakage. "
            "Within-FOV correlations demean predictions and targets within fields of view containing at least three stained cells; "
            "label reliability ceilings reflect unstained background-variance estimates."
        ),
        params={
            "Avg-Pool ViT-Large": f"clean 6-way={vit_cb:.1f}%, T/B/NK={vit_b3:.1f}%, B={float(sc.loc['n161_s2_sbl_ens2 [lin]', 'clean_rec_B'])*100:.1f}%, PR-AUC={float(sc.loc['n161_s2_sbl_ens2 [lin]', 'clean_macro_prauc']):.3f}",
            "CLS-Token ViT-Large": f"clean 6-way={tok_cb:.1f}%, T/B/NK={tok_b3:.1f}%, B={float(sc.loc['n170_s2_sbl_tok_ens2 [lin]', 'clean_rec_B'])*100:.1f}%, PR-AUC={float(sc.loc['n170_s2_sbl_tok_ens2 [lin]', 'clean_macro_prauc']):.3f}",
            "FOV-Coupled ConvNeXt": f"worst-marker r={fov_min:.4f}, HLA-DR={fov_hla:.4f}, clean 6-way={float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_bal'])*100:.1f}%, T/B/NK={float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_bal3'])*100:.1f}%",
            "ConvNeXt + CLS-Token ViT": f"clean 6-way={mix_cb:.1f}%, T/B/NK={mix_b3:.1f}%, B={mix_b_rec:.1f}%, NK={mix_nk_rec:.1f}%, T={mix_t_rec:.1f}%, PR-AUC={float(sc.loc[cm_arm, 'clean_macro_prauc']):.3f}",
            "Full Cross-Family + Prior": f"CD19 pooled/within-FOV={ens_cd19_p:.3f}/{ens_cd19_w:.3f}, CD56={ens_cd56_p:.3f}/{ens_cd56_w:.3f}, HLA-DR={ens_hla:.4f}, CD123={r_pooled[3]:.4f}",
        },
        panels={
            "a": {
                "legend": f"Row-normalized clean-FOV six-lineage confusion matrix (%) for the ConvNeXt plus CLS-Token ViT ensemble ({mix_cb:.1f}% 6-way balanced accuracy, {mix_b3:.1f}% three-way T/B/NK accuracy).",
                "why": "Confusion matrix heatmap with numerical cell values directly quantifies residual T/B/NK cross-confusion versus myeloid gates.",
            },
            "b": {
                "legend": "Clean-FOV six-lineage balanced accuracy, T/B/NK three-way balanced accuracy, B-cell recall, and macro PR-AUC across four architectural and FOV-coupling steps.",
                "why": "Grouped bar chart isolates the gain from CLS-token pooling and cross-family complementarity across matched aggregate metrics.",
            },
            "c": {
                "legend": f"Pooled cross-draw Pearson r, within-FOV Pearson r, and primary unstained-slide reliability ceiling across all eight single surface markers for Full Cross-Family plus Prior; dashed line marks r = 0.80.",
                "why": "Side-by-side bars separate genuinely model-limited markers (HLA-DR, CD123) from sparse markers capped by field-of-view background variance (CD19, CD56).",
            },
        },
        arrangement="Panel a shows per-lineage confusion of the top lymphocyte blend, panel b quantifies clean-FOV classification gains across models, and panel c contrasts pooled versus within-FOV marker correlations against reliability ceilings.",
    )
    print("DELIVERED:", OUT / "BSCCM_cls_token_and_fov_coupled_breakthrough")


if __name__ == "__main__":
    main()
