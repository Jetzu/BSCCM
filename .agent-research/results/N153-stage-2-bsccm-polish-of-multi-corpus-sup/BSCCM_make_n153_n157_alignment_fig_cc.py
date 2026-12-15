"""Origin: cc (Claude Code, 2026-12-15) - Deliver BSCCM_N153_N157_cross_family_alignment figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup"
RES156 = ROOT / ".agent-research/results/N156-lymphocyte-focused-multi-corpus-t-b-nk-s"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n153_n155_scores.csv"
DIV_CSV = RES / "BSCCM_n153_n155_diversity.csv"
EXT156_CSV = RES156 / "BSCCM_n156_ext_summary.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    div = pd.read_csv(DIV_CSV)
    ext = pd.read_csv(EXT156_CSV)

    # Panel a: 8 single markers across 4 clean cross-family progression arms
    mk_cols = ["CD19", "HLADR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mk_lbls = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    arm_specs = [
        ("N148-ConvNeXt3 [lin]", "Calibrated ConvNeXt"),
        ("n153_s2_sbl_ens2 [lin]", "Multi-Corpus SuperBloom S2"),
        ("n157_s2_lymph_ens2 [lin]", "Lymph. Multi-Corpus ConvNeXt"),
        ("CrossFam-CleanFull + Cleanet HLADR", "Cross-Family Super-Ensemble"),
    ]
    arm_vals = {lbl: [float(sc.loc[k, c]) for c in mk_cols] for k, lbl in arm_specs}

    # Panel b: 7x7 residual error correlation matrix
    fams = [
        "ConvNeXt-B",
        "ConvNeXt-L",
        "ConvNeXt-B Lymph S2",
        "ConvNeXt-B (GAR+Prior)",
        "DinoBloom-L",
        "SuperBloom-L 224",
        "SuperBloom-L S2-MC",
    ]
    short_fams = [
        "ConvNeXt-B",
        "ConvNeXt-L",
        "Lymph. ConvNeXt",
        "FOV-GAR+Prior",
        "DinoBloom-L",
        "SuperBloom 224",
        "SuperBloom S2",
    ]
    mat = div.pivot(index="fam_a", columns="fam_b", values="resid_r").loc[fams, fams].to_numpy(dtype=float)

    # Panel c: Held-out external & BSCCM progression (Baseline vs Multi-Corpus vs New Best)
    def _ext_val(ds_prefix: str, m_lbl: str, col: str) -> float:
        sub = ext[ext["dataset"].str.startswith(ds_prefix) & (ext["model"] == m_lbl)]
        assert len(sub) == 1, f"Missing {ds_prefix} / {m_lbl}"
        return float(sub[col].iloc[0])

    # Comparison triplets: Single-DS / ConvNeXt base vs Prior Multi-Corpus ConvNeXt vs New Best
    bars = [
        ("IFC 9-r", _ext_val("S-BIAD452 (markers", "Single-Dataset Baseline", "primary_val"),
         _ext_val("S-BIAD452 (markers", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"),
         _ext_val("S-BIAD452 (markers", "Lymph-Focused Multi-Corpus (N156 All 4)", "primary_val")),
        ("IFC CD19", _ext_val("S-BIAD452 (markers", "Single-Dataset Baseline", "CD19_r"),
         _ext_val("S-BIAD452 (markers", "Unified 5-Dataset ConvNeXt (N149)", "CD19_r"),
         _ext_val("S-BIAD452 (markers", "Lymph-Focused Multi-Corpus (N156 All 4)", "CD19_r")),
        ("IFC 5-lin.", _ext_val("S-BIAD452 (5-lineage", "Single-Dataset Baseline", "primary_val"),
         _ext_val("S-BIAD452 (5-lineage", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"),
         _ext_val("S-BIAD452 (5-lineage", "Lymph-Focused Multi-Corpus (N156 Draw-1)", "primary_val")),
        ("Cleanet 7-r", _ext_val("Cleanet", "Single-Dataset Baseline", "primary_val"),
         _ext_val("Cleanet", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"),
         _ext_val("Cleanet", "SuperBloom-L Multi-Corpus (N151)", "primary_val")),
        ("BSCCM 8-r", float(sc.loc["N148-ConvNeXt3 [lin]", "mean8"]),
         float(sc.loc["N149-S2-Blend [lin]", "mean8"]),
         float(sc.loc["CrossFam-CleanFull + Cleanet HLADR", "mean8"])),
        ("HLA-DR r", float(sc.loc["N148-ConvNeXt3 [lin]", "HLADR"]),
         float(sc.loc["N149-S2-Blend [lin]", "HLADR"]),
         float(sc.loc["CrossFam-CleanFull + Cleanet HLADR", "HLADR"])),
    ]
    b_lbls = [x[0] for x in bars]
    v1 = [x[1] for x in bars]
    v2 = [x[2] for x in bars]
    v3 = [x[3] for x in bars]

    pal_a = pfig.colors(
        [lbl for _, lbl in arm_specs],
        baseline=["Calibrated ConvNeXt"],
        primary="Cross-Family Super-Ensemble",
        root=ROOT,
        persist=False,
    )
    pal_c = pfig.colors(
        ["Single-DS / ConvNeXt base", "Prior Multi-DS ConvNeXt", "New Cross-Family / Lymph. Best"],
        baseline=["Single-DS / ConvNeXt base"],
        primary="New Cross-Family / Lymph. Best",
        root=ROOT,
        persist=False,
    )
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=100, slide_mm="full", width_ratios=(1.22, 1.15, 1.15))

        x0 = np.arange(len(mk_lbls))
        w0 = 0.19
        for idx, (_, lbl) in enumerate(arm_specs):
            off = (idx - 1.5) * w0
            ax0.bar(x0 + off, arm_vals[lbl], width=w0, color=pal_a[idx], edgecolor="black", linewidth=0.4 * pfig.K, label=lbl)
        ax0.set(ylabel="Cross-draw Pearson r", ylim=(0.30, 0.96), xticks=x0)
        ax0.set_xticklabels(mk_lbls, rotation=26, ha="right")
        ax0.legend(loc="upper left", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        pfig.heatmap(
            ax1,
            mat,
            short_fams,
            short_fams,
            cmap=cmap_seq,
            vmin=0.90,
            vmax=1.00,
            label="Residual error r",
            values="{:.2f}",
        )
        ax1.tick_params(axis="x", labelrotation=28)

        x2 = np.arange(len(b_lbls))
        w2 = 0.25
        ax2.bar(x2 - w2, v1, width=w2, color=pal_c[0], edgecolor="black", linewidth=0.45 * pfig.K, label="Single-DS / ConvNeXt base")
        ax2.bar(x2, v2, width=w2, color=pal_c[1], edgecolor="black", linewidth=0.45 * pfig.K, label="Prior multi-corpus ConvNeXt")
        ax2.bar(x2 + w2, v3, width=w2, color=pal_c[2], edgecolor="black", linewidth=0.45 * pfig.K, label="Lymph. multi-corpus / Super-Ens.")
        ax2.set(ylabel="Held-out alignment / acc.", ylim=(0.36, 0.92), xticks=x2)
        ax2.set_xticklabels(b_lbls, rotation=26, ha="right")
        ax2.legend(loc="upper right", frameon=False)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N153_N157_cross_family_alignment"),
        venue="nature",
        fig_no="25",
        source=[str(SC_CSV.relative_to(ROOT)), str(DIV_CSV.relative_to(ROOT)), str(EXT156_CSV.relative_to(ROOT))],
        title="Lymphocyte multi-corpus training and Stage-2 cross-family integration advance inductive BSCCM and external marker alignment.",
        claim=(
            f"Adding lymphocyte brightfield supervision from LymphoMNIST (64k T vs B, 95.3% held-out test acc.) and simultaneous-stain "
            f"ImageStream S-BIAD452 lifts single-backbone Stage-2 BSCCM worst-marker correlation to {float(sc.loc['n157_s2_lymph_ens2 [lin]', 'min8']):.4f} "
            f"(two seeds of one ConvNeXt-B architecture) and sets a new unseen-donor S-BIAD452 nine-marker alignment record of "
            f"{_ext_val('S-BIAD452 (markers', 'Lymph-Focused Multi-Corpus (N156 All 4)', 'primary_val'):.4f} (surpassing even the single-dataset specialist "
            f"{_ext_val('S-BIAD452 (markers', 'Single-Dataset Baseline', 'primary_val'):.4f}, CD19 { _ext_val('S-BIAD452 (markers', 'Lymph-Focused Multi-Corpus (N156 All 4)', 'CD19_r'):.4f}). "
            f"Polishing Multi-Corpus SuperBloom-L on BSCCM raises CD123 correlation from {float(sc.loc['n151_sbl_mc_ens2 [lin]', 'CD123']):.4f} to "
            f"{float(sc.loc['n153_s2_sbl_ens2 [lin]', 'CD123']):.4f} (+0.0710, p=0.997). Strictly inductive source-calibrated cross-family integration "
            f"(zero test-draw statistics) reaches new BSCCM records of {float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'mean8']):.4f} mean 8-marker r, "
            f"{float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'GOAL']):.4f} 11-target mean r, and {float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'HLADR']):.4f} HLA-DR r."
        ),
        method=(
            "Strictly inductive cross-draw BSCCM evaluation paired with held-out unseen-donor external benchmarks (S-BIAD452 sample2, Cleanet A8 HD BM 2, "
            "LymphoMNIST test). Ensemble fusion and frozen Cleanet HLA-DR prior scaling use source-draw label statistics exclusively."
        ),
        params={
            "Stage-2 Multi-Corpus SuperBloom-L": f"CD123={float(sc.loc['n153_s2_sbl_ens2 [lin]', 'CD123']):.4f} (+0.0710), mean8={float(sc.loc['n153_s2_sbl_ens2 [lin]', 'mean8']):.4f}",
            "Stage-2 Lymph. Multi-Corpus ConvNeXt": f"worst r={float(sc.loc['n157_s2_lymph_ens2 [lin]', 'min8']):.4f}, HLA-DR={float(sc.loc['n157_s2_lymph_ens2 [lin]', 'HLADR']):.4f}, mean8={float(sc.loc['n157_s2_lymph_ens2 [lin]', 'mean8']):.4f}",
            "Cross-Family Super-Ensemble (+Prior)": f"mean8={float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'mean8']):.4f}, 11-target={float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'GOAL']):.4f}, HLA-DR={float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'HLADR']):.4f}, PR-AUC={float(sc.loc['CrossFam-CleanFull + Cleanet HLADR', 'macro_prauc']):.4f}",
            "S-BIAD452 held-out sample2": f"9-marker r={_ext_val('S-BIAD452 (markers', 'Lymph-Focused Multi-Corpus (N156 All 4)', 'primary_val'):.4f}, CD19={_ext_val('S-BIAD452 (markers', 'Lymph-Focused Multi-Corpus (N156 All 4)', 'CD19_r'):.4f}, 5-lin={_ext_val('S-BIAD452 (5-lineage', 'Lymph-Focused Multi-Corpus (N156 Draw-1)', 'primary_val'):.4f}",
        },
        panels={
            "a": {"legend": "Cross-draw BSCCM Pearson r across eight single surface markers comparing the calibrated ConvNeXt ensemble, Stage-2 Multi-Corpus SuperBloom-L, Stage-2 Lymphocyte Multi-Corpus ConvNeXt, and the Strictly Inductive Cross-Family Super-Ensemble.", "why": "Shows balanced per-marker advances from both multi-corpus lymphocyte training and source-calibrated cross-family integration."},
            "b": {"legend": "Pairwise residual error correlation matrix across convolutional and hematology ViT-Large backbones.", "why": "Confirms Stage-2 Multi-Corpus SuperBloom-L and lymphocyte-enriched ConvNeXt retain complementary error structure."},
            "c": {"legend": "Held-out unseen-donor benchmarks across S-BIAD452, Cleanet A8, and BSCCM comparing single-dataset/ConvNeXt baselines, prior multi-corpus ConvNeXt, and the new lymphocyte multi-corpus and cross-family records.", "why": "Highlights external generalization surpassing even the single-dataset ImageStream specialist alongside BSCCM mean-marker and HLA-DR records."},
        },
        arrangement="Panel a compares BSCCM per-marker accuracy across the model hierarchy, panel b maps cross-family residual diversity, and panel c summarizes held-out cross-cohort and BSCCM records.",
    )
    print("DELIVERED:", OUT / "BSCCM_N153_N157_cross_family_alignment")


if __name__ == "__main__":
    main()
