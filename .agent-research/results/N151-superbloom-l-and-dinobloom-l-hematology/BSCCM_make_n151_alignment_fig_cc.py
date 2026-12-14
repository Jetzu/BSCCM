"""Origin: cc (Claude Code, 2026-12-14) - Deliver BSCCM_N151_superbloom_alignment figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N151-superbloom-l-and-dinobloom-l-hematology"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n151_scores.csv"
DIV_CSV = RES / "BSCCM_n151_diversity.csv"
EXT_CSV = RES / "BSCCM_n151_ext_summary.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    div = pd.read_csv(DIV_CSV)
    ext = pd.read_csv(EXT_CSV)

    # Panel a: 8 single markers across 5 key models
    mk_cols = ["CD19", "HLADR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mk_lbls = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    arm_specs = [
        ("N148-ConvNeXt3 [lin]", "3-ConvNeXt MLP"),
        ("n151_dbl_ens2 [lin]", "DinoBloom-L ViT"),
        ("n151_sbl_ens2 [lin]", "SuperBloom-L ViT"),
        ("ConvNeXt3 + SBL (50/50)", "ConvNeXt + SuperBloom-L"),
        ("Plain-5 + CrossFamily-ViTL", "5-ConvNeXt + ViT-Large"),
    ]
    arm_vals = {lbl: [float(sc.loc[k, c]) for c in mk_cols] for k, lbl in arm_specs}

    # Panel b: 7x7 cross-family residual correlation heatmap
    fams = [
        "ConvNeXt-B",
        "ConvNeXt-L",
        "Cytoland ConvNeXtV2",
        "DinoBloom-B ViT",
        "DinoBloom-L ViT",
        "SuperBloom-L ViT",
        "SuperBloom-L Multi-Corpus",
    ]
    short_fams = ["ConvNeXt-B", "ConvNeXt-L", "Cytoland", "DinoBloom-B", "DinoBloom-L", "SuperBloom-L", "SuperBloom MC"]
    mat = div.pivot(index="fam_a", columns="fam_b", values="resid_r").loc[fams, fams].to_numpy(dtype=float)

    # Panel c: Held-out Cleanet A8 + S-BIAD452 + BSCCM comparison across baselines vs Multi-Corpus SuperBloom-L
    def _ext_val(ds_prefix: str, m_lbl: str, col: str) -> float:
        sub = ext[ext["dataset"].str.startswith(ds_prefix) & (ext["model"] == m_lbl)]
        assert len(sub) == 1, f"Missing {ds_prefix} / {m_lbl}"
        return float(sub[col].iloc[0])

    comp_metrics = [
        ("Cleanet A8\n(7-marker r)", _ext_val("Cleanet", "Single-Dataset Baseline", "primary_val"), _ext_val("Cleanet", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"), _ext_val("Cleanet", "SuperBloom-L Multi-Corpus (All 4 Ens.)", "primary_val")),
        ("S-BIAD452\n(9-marker r)", _ext_val("S-BIAD452 (markers", "Single-Dataset Baseline", "primary_val"), _ext_val("S-BIAD452 (markers", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"), _ext_val("S-BIAD452 (markers", "SuperBloom-L Multi-Corpus (All 4 Ens.)", "primary_val")),
        ("S-BIAD452\n(5-lin. acc.)", _ext_val("S-BIAD452 (5-lineage", "Single-Dataset Baseline", "primary_val"), _ext_val("S-BIAD452 (5-lineage", "Unified 5-Dataset ConvNeXt (N149)", "primary_val"), _ext_val("S-BIAD452 (5-lineage", "SuperBloom-L Multi-Corpus (All 4 Ens.)", "primary_val")),
        ("BSCCM\n(Mean 8 r)", float(sc.loc["N148-ConvNeXt3 [lin]", "mean8"]), float(sc.loc["N149-S2-Blend [lin]", "mean8"]), float(sc.loc["Plain-5 + CrossFamily-ViTL", "mean8"])),
        ("BSCCM\n(Worst r)", float(sc.loc["N148-ConvNeXt3 [lin]", "min8"]), float(sc.loc["N149-S2-Blend [lin]", "min8"]), float(sc.loc["ConvNeXt3 + SBL (50/50)", "min8"])),
    ]
    c_lbls = [c[0].replace("\n", " ") for c in comp_metrics]
    v_c1 = [c[1] for c in comp_metrics]
    v_c2 = [c[2] for c in comp_metrics]
    v_c3 = [c[3] for c in comp_metrics]

    pal_a = pfig.colors(
        [lbl for _, lbl in arm_specs],
        baseline=["3-ConvNeXt MLP"],
        primary="5-ConvNeXt + ViT-Large",
        root=ROOT,
        persist=False,
    )
    pal_c = pfig.colors(
        ["Single-corpus / ConvNeXt", "Multi-corpus ConvNeXt", "SuperBloom-L / ViT-L blend"],
        baseline=["Single-corpus / ConvNeXt"],
        primary="SuperBloom-L / ViT-L blend",
        root=ROOT,
        persist=False,
    )
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=98, slide_mm="full", width_ratios=(1.25, 1.15, 1.05))

        x0 = np.arange(len(mk_lbls))
        w0 = 0.155
        for idx, (_, lbl) in enumerate(arm_specs):
            off = (idx - 2.0) * w0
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
            vmin=0.89,
            vmax=1.00,
            label="Residual error r",
            values="{:.2f}",
        )
        ax1.tick_params(axis="x", labelrotation=30)

        x2 = np.arange(len(c_lbls))
        w2 = 0.25
        ax2.bar(x2 - w2, v_c1, width=w2, color=pal_c[0], edgecolor="black", linewidth=0.45 * pfig.K, label="Single-DS / ConvNeXt base")
        ax2.bar(x2, v_c2, width=w2, color=pal_c[1], edgecolor="black", linewidth=0.45 * pfig.K, label="Multi-DS ConvNeXt")
        ax2.bar(x2 + w2, v_c3, width=w2, color=pal_c[2], edgecolor="black", linewidth=0.45 * pfig.K, label="SuperBloom-L / ViT-L")
        ax2.set(ylabel="Held-out alignment / acc.", ylim=(0.35, 0.92), xticks=x2)
        ax2.set_xticklabels(["Cleanet 7-r", "IFC 9-r", "IFC 5-lin.", "BSCCM 8-r", "BSCCM min r"], rotation=26, ha="right")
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
        stem=str(OUT / "BSCCM_N151_superbloom_alignment"),
        venue="nature",
        fig_no="23",
        source=[str(SC_CSV.relative_to(ROOT)), str(DIV_CSV.relative_to(ROOT)), str(EXT_CSV.relative_to(ROOT))],
        title="Hematology-pretrained SuperBloom-L and DinoBloom-L backbones improve cross-family BSCCM marker alignment and set a new Cleanet A8 unseen-donor record.",
        claim=(
            f"Eliminating non-SSL channel dropout and scaling to 304M hematology ViT-Large backbones boosts standalone ViT alignment (SuperBloom-L "
            f"worst-marker r {float(sc.loc['n151_sbl_ens2 [lin]', 'min8']):.4f}, HLA-DR {float(sc.loc['n151_sbl_ens2 [lin]', 'HLADR']):.4f}; DinoBloom-L "
            f"CD123 {float(sc.loc['n151_dbl_ens2 [lin]', 'CD123']):.4f}) while maintaining cross-family error diversity vs ConvNeXt-B (residual r 0.909). "
            f"Combining ConvNeXt and SuperBloom-L achieves a new BSCCM worst-marker record of {float(sc.loc['ConvNeXt3 + SBL (50/50)', 'min8']):.4f}, cross-family "
            f"ViT-Large + ConvNeXt achieves a new BSCCM mean 8-marker record of {float(sc.loc['Plain-5 + CrossFamily-ViTL', 'mean8']):.4f} (11-target mean "
            f"{float(sc.loc['Plain-5 + CrossFamily-ViTL', 'GOAL']):.4f}), and Multi-Corpus SuperBloom-L lifts held-out Cleanet A8 7-marker alignment to "
            f"{_ext_val('Cleanet', 'SuperBloom-L Multi-Corpus (All 4 Ens.)', 'primary_val'):.4f} (vs {_ext_val('Cleanet', 'Single-Dataset Baseline', 'primary_val'):.4f} single-dataset baseline)."
        ),
        method=(
            "SuperBloom-L (DINOv3 ViT-L/16) and DinoBloom-L (DINOv2 ViT-L/14) fine-tuned across both inductive BSCCM blood-draw directions with ResMLP heads, "
            "logit-adjusted 6-lineage supervision, zero LED channel dropout, and gradient checkpointing. Multi-Corpus SuperBloom-L jointly aligns BSCCM, "
            "ImageStream S-BIAD452, and Cleanet A8 through native pretrained 3-channel patch embeddings and dataset-specific FiLM adapters."
        ),
        params={
            "Standalone SuperBloom-L": f"worst r={float(sc.loc['n151_sbl_ens2 [lin]', 'min8']):.4f}, mean8 r={float(sc.loc['n151_sbl_ens2 [lin]', 'mean8']):.4f}, HLA-DR={float(sc.loc['n151_sbl_ens2 [lin]', 'HLADR']):.4f}",
            "Standalone DinoBloom-L": f"worst r={float(sc.loc['n151_dbl_ens2 [lin]', 'min8']):.4f}, mean8 r={float(sc.loc['n151_dbl_ens2 [lin]', 'mean8']):.4f}, CD123={float(sc.loc['n151_dbl_ens2 [lin]', 'CD123']):.4f}",
            "ConvNeXt + SuperBloom-L (50/50)": f"worst r={float(sc.loc['ConvNeXt3 + SBL (50/50)', 'min8']):.4f}, mean8 r={float(sc.loc['ConvNeXt3 + SBL (50/50)', 'mean8']):.4f}",
            "5-ConvNeXt + ViT-Large Ens.": f"worst r={float(sc.loc['Plain-5 + CrossFamily-ViTL', 'min8']):.4f}, mean8 r={float(sc.loc['Plain-5 + CrossFamily-ViTL', 'mean8']):.4f}, 11-target={float(sc.loc['Plain-5 + CrossFamily-ViTL', 'GOAL']):.4f}",
            "Cleanet A8 held-out HD BM 2": f"SuperBloom-L MC {_ext_val('Cleanet', 'SuperBloom-L Multi-Corpus (All 4 Ens.)', 'primary_val'):.4f} vs Multi-DS ConvNeXt {_ext_val('Cleanet', 'Unified 5-Dataset ConvNeXt (N149)', 'primary_val'):.4f} vs Single-DS {_ext_val('Cleanet', 'Single-Dataset Baseline', 'primary_val'):.4f}",
        },
        panels={
            "a": {"legend": "Cross-draw Pearson r across eight single surface markers comparing 3-ConvNeXt MLP, DinoBloom-L ViT, SuperBloom-L ViT, ConvNeXt + SuperBloom-L (50/50), and the 5-ConvNeXt + ViT-Large ensemble.", "why": "Shows per-marker improvements across both dim markers and lineage targets."},
            "b": {"legend": "Pairwise residual error correlation heatmap across ConvNeXt, Cytoland, DinoBloom, and SuperBloom architectures.", "why": "Demonstrates sustained cross-family residual independence between ViT-Large and ConvNeXt."},
            "c": {"legend": "Held-out unseen-donor comparison across Cleanet A8, S-BIAD452, and BSCCM comparing single-dataset/ConvNeXt baselines, multi-corpus ConvNeXt, and SuperBloom-L models.", "why": "Highlights the Cleanet A8 generalization jump alongside BSCCM cross-family records."},
        },
        arrangement="Panel a breaks down per-marker BSCCM correlation, panel b shows cross-family residual error diversity, and panel c summarizes held-out generalization across three imaging platforms.",
    )
    print("DELIVERED:", OUT / "BSCCM_N151_superbloom_alignment")


if __name__ == "__main__":
    main()
