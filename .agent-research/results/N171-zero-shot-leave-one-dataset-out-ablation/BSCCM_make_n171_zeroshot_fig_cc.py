"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_zeroshot_heldout_dataset_ablation Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES_171 = ROOT / ".agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

ZS_CSV = RES_171 / "BSCCM_n171_zeroshot_ablation.csv"
CM_CSV = RES_171 / "BSCCM_n171_zeroshot_confusion.csv"
MS_CSV = RES_171 / "BSCCM_n171_matched_stem_ablation.csv"


def main():
    zs = pd.read_csv(ZS_CSV)
    cm_df = pd.read_csv(CM_CSV)
    ms = pd.read_csv(MS_CSV).set_index("key")

    # Panel a: Strict Zero-Shot Transfer vs Wrong-Stem Control vs Matched-Stem Donor-Holdout on BBBC045 (4 classes)
    bb_all = zs[(zs["dataset"] == "BBBC045_All13") & (zs["film_mode"] == "ifc_film")].set_index("arm")
    a_specs = [
        ("2-Corp. CNN", 100.0 * float(bb_all.loc["2-Corpus CNN (BSCCM+IFC)", "bal_acc"]), "Strict Zero-Shot (13 donors)"),
        ("3-Corp. CNN", 100.0 * float(bb_all.loc["3-Corpus CNN (+Cleanet)", "bal_acc"]), "Strict Zero-Shot (13 donors)"),
        ("4-Corp. CNN", 100.0 * float(bb_all.loc["4-Corpus CNN (+LymphoMNIST)", "bal_acc"]), "Strict Zero-Shot (13 donors)"),
        ("4-Corp. SuperBloom", 100.0 * float(bb_all.loc["4-Corpus SuperBloom-L ViT", "bal_acc"]), "Strict Zero-Shot (13 donors)"),
        ("5-Corp. CNN (wrong)", 100.0 * float(bb_all.loc["5-Corpus CNN (+BBBC045, Ref)", "bal_acc"]), "Wrong-Stem Control (13 donors)"),
        ("5-Corp. DinoBloom (wrong)", 100.0 * float(bb_all.loc["5-Corpus DinoBloom-L ViT (Ref)", "bal_acc"]), "Wrong-Stem Control (13 donors)"),
        ("5-Corp. CNN (match)", 100.0 * float(ms.loc["n164_s1_cnxb", "bbbc045_bal4"]), "Matched-Stem Unseen Donor (2 donors)"),
        ("5-Corp. DinoBloom (match)", 100.0 * float(ms.loc["n163_s1_dbl_lymph", "bbbc045_bal4"]), "Matched-Stem Unseen Donor (2 donors)"),
    ]
    a_lbls = [s[0] for s in a_specs]
    a_vals = [s[1] for s in a_specs]
    a_regimes = [s[2] for s in a_specs]

    # Panel b: Matched-Stem Unseen-Donor Generalization Across Corpus Ladder (2 -> 5 Corpora)
    b_arms = [
        ("n171_ab1_bs_ifc", "2-Corpus CNN"),
        ("n171_ab2_bs_ifc_cl", "3-Corpus CNN"),
        ("n159_s1_cnxb", "4-Corpus CNN"),
        ("n164_s1_cnxb", "5-Corpus CNN"),
        ("n161_s1_sbl_lymph", "4-Corpus SuperBloom-L"),
        ("n163_s1_dbl_lymph", "5-Corpus DinoBloom-L"),
    ]
    b_lbls = [x[1] for x in b_arms]
    cl_zs_val = 100.0 * float(
        zs[(zs["arm"] == "2-Corpus CNN (BSCCM+IFC)") & (zs["dataset"] == "Cleanet_HDBM2")]["bal_acc"].iloc[0]
    )
    b_bsccm = [100.0 * float(ms.loc[k, "bsccm_b10_cbal"]) for k, _ in b_arms]
    b_ifc = [100.0 * float(ms.loc[k, "ifc_bal5"]) for k, _ in b_arms]
    b_cleanet = [
        cl_zs_val if pd.isna(ms.loc[k, "cleanet_bal5"]) else 100.0 * float(ms.loc[k, "cleanet_bal5"])
        for k, _ in b_arms
    ]

    # Panel c: Zero-Shot BBBC045 4x4 Confusion Matrix (4-Corpus SuperBloom-L ViT, 96,063 cells, 13 donors)
    lins4 = ["T", "B", "Mono", "Neutro"]
    lins4_disp = ["T", "B", "Mono.", "Neutro."]
    sub_cm = cm_df[
        (cm_df["arm"] == "4-Corpus SuperBloom-L ViT")
        & (cm_df["dataset"] == "BBBC045_All13")
        & (cm_df["film_mode"] == "ifc_film")
    ]
    mat_cm = 100.0 * sub_cm.pivot(index="true", columns="pred", values="recall").loc[lins4, lins4].to_numpy(dtype=float)

    pal_a = pfig.colors(
        ["Strict Zero-Shot (13 donors)", "Wrong-Stem Control (13 donors)", "Matched-Stem Unseen Donor (2 donors)"],
        baseline=["Wrong-Stem Control (13 donors)"],
        primary="Strict Zero-Shot (13 donors)",
        root=ROOT,
        persist=False,
    )
    regime_color = {
        "Strict Zero-Shot (13 donors)": pal_a[0],
        "Wrong-Stem Control (13 donors)": pal_a[1],
        "Matched-Stem Unseen Donor (2 donors)": pal_a[2],
    }
    pal_b = pfig.colors(
        ["BSCCM Held-Out Draw (6-way)", "S-BIAD452 Unseen Donor (5-way)", "Cleanet A8 Unseen Donor (5-way)"],
        baseline=["Cleanet A8 Unseen Donor (5-way)"],
        primary="BSCCM Held-Out Draw (6-way)",
        root=ROOT,
        persist=False,
    )
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=104, slide_mm="full", width_ratios=(1.15, 1.15, 0.90))
        k = pfig.K

        # Panel a
        x0 = np.arange(len(a_specs))
        seen_leg = set()
        for idx in range(len(a_specs)):
            reg = a_regimes[idx]
            lbl = reg if reg not in seen_leg else None
            seen_leg.add(reg)
            ax0.bar(
                x0[idx],
                a_vals[idx],
                width=0.68,
                color=regime_color[reg],
                edgecolor="black",
                linewidth=0.45 * k,
                label=lbl,
            )
        ax0.axhline(25.0, color="#94A3B8", linestyle=":", linewidth=0.85 * k)
        ax0.set(ylabel="4-class balanced accuracy on BBBC045 (%)", ylim=(0.0, 122.0), xticks=x0)
        ax0.set_xticklabels(a_lbls, rotation=34, ha="right")
        ax0.legend(loc="upper left", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        x1 = np.arange(len(b_arms))
        w1 = 0.26
        ax1.bar(x1 - w1, b_bsccm, width=w1, color=pal_b[0], edgecolor="black", linewidth=0.45 * k, label="BSCCM Held-Out Draw (6-way)")
        ax1.bar(x1, b_ifc, width=w1, color=pal_b[1], edgecolor="black", linewidth=0.45 * k, label="S-BIAD452 Unseen Donor (5-way)")
        ax1.bar(x1 + w1, b_cleanet, width=w1, color=pal_b[2], edgecolor="black", linewidth=0.45 * k, label="Cleanet A8 Unseen Donor (5-way)")
        ax1.set(ylabel="Matched-stem balanced accuracy (%)", ylim=(0.0, 114.0), xticks=x1)
        ax1.set_xticklabels(b_lbls, rotation=32, ha="right")
        ax1.legend(loc="upper right", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        pfig.heatmap(
            ax2,
            mat_cm,
            lins4_disp,
            lins4_disp,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=100.0,
            label="Row %",
            values="{:.0f}",
        )
        ax2.set(
            xlabel="Predicted (Zero-Shot SuperBloom-L: 44.5% bal.)",
            ylabel="True BBBC045 lineage (96,063 cells)",
        )
        ax2.tick_params(axis="x", labelrotation=24)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_zeroshot_heldout_dataset_ablation"),
        venue="nature",
        fig_no="40",
        source=[str(ZS_CSV.relative_to(ROOT)), str(MS_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Leave-one-dataset-out ablation separates cross-corpus morphological generalization from instrument-stem shift.",
        claim=(
            f"Holding out an entire 13-donor imaging flow dataset (BBBC045, 96,063 cells, zero images or labels seen) reveals that adding training "
            f"corpora steadily improves strict zero-shot balanced accuracy from 34.1% (2-corpus CNN) to 38.9% (+Cleanet A8), 40.0% (+LymphoMNIST), and "
            f"44.5% with SuperBloom-L ViT (T recall 97.2%, Neutrophil recall 78.3%). However, routing BBBC045 through a mismatched instrument stem limits "
            f"even 5-corpus models trained on BBBC045 to 38.4% (CNN) and 54.8% (DinoBloom-L), compared with 97.0% and 97.3% when using the matched input stem. "
            f"Across the 2-to-5 corpus ladder, matched-stem generalization remains stable on held-out BSCCM blood draws (69.0%-70.7% clean 6-way) and unseen S-BIAD452 donors (77.1%-79.4%)."
        ),
        method=(
            "Controlled leave-one-dataset-out ablation across Stage-1 models trained on cumulative 2-to-5 corpus mixtures using identical "
            "source-draw BSCCM training splits. Zero-shot models never saw BBBC045 images, stems, or labels and were evaluated across all 96,063 cells "
            "via the S-BIAD452 three-channel brightfield/darkfield stem with its corresponding conditioning embedding, contrasted against matched-stem unseen-donor evaluation."
        ),
        params={
            "Strict Zero-Shot BBBC045 (96k cells)": f"2-Corp CNN=34.1%, 3-Corp CNN=38.9%, 4-Corp CNN=40.0%, 4-Corp SuperBloom-L=44.5% (chance=25.0%)",
            "Stem Adaptation Gap (BBBC045)": f"5-Corp CNN wrong-stem=38.4% vs matched=97.0%; 5-Corp DinoBloom-L wrong-stem=54.8% vs matched=97.3%",
            "Zero-Shot Cleanet (2-Corp)": f"{cl_zs_val:.1f}% zero-shot vs 38.5%-41.3% matched-stem unseen donor",
        },
        panels={
            "a": {
                "legend": "Four-class balanced accuracy (%) on completely unseen BBBC045 (13 donors, 96,063 cells) across cumulative training corpora versus wrong-stem and matched-stem controls.",
                "why": "Separates genuine cross-corpus representation gains (+10.4 percentage points zero-shot from 2-corpus CNN to 4-corpus SuperBloom-L) from the unshared per-instrument input-stem bottleneck.",
            },
            "b": {
                "legend": "Matched-stem held-out blood-draw (BSCCM 6-way clean) and unseen-donor (S-BIAD452, Cleanet A8 5-way) balanced accuracy (%) across the 2-to-5 corpus ablation.",
                "why": "Confirms that adding external cytometry corpora avoids dataset-specific degradation on primary and secondary validation cohorts.",
            },
            "c": {
                "legend": "Row-normalized 4x4 zero-shot confusion matrix (%) on 96,063 unseen BBBC045 cells for 4-corpus SuperBloom-L (44.5% balanced accuracy).",
                "why": "Shows strong cross-instrument transfer on T cells (97%) and Neutrophils (78%), alongside optical-contrast collapse of B cells into T cells without stem calibration.",
            },
        },
        arrangement="Three-panel leave-one-dataset-out generalization study comparing strict zero-shot vs. stem-matched transfer (a), matched-stem held-out donor stability across 2-5 corpora (b), and zero-shot BBBC045 confusion structure (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_zeroshot_heldout_dataset_ablation")


if __name__ == "__main__":
    main()
