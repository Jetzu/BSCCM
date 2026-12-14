"""Origin: cc (Claude Code, 2026-12-14) - Deliver N150 cross-family foundation figure (zero internal IDs)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N150-cross-family-calibrated-foundation-backb"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")

SC_CSV = RES / "BSCCM_n150_scores.csv"
DIV_CSV = RES / "BSCCM_n150_diversity.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    div = pd.read_csv(DIV_CSV)

    fams = ["ConvNeXt-B", "ConvNeXt-L", "ConvNeXt-S", "DINOv3-B ViT", "DinoBloom-B ViT", "Cytoland ConvNeXtV2"]
    short_fams = ["ConvNeXt-B", "ConvNeXt-L", "ConvNeXt-S", "DINOv3-B", "DinoBloom-B", "Cytoland"]
    mat = div.pivot(index="fam_a", columns="fam_b", values="resid_r").loc[fams, fams].to_numpy(dtype=float)

    # Panel b: 4 difficult + 4 lineage markers across key single-family & cross-family models
    mk_cols = ["CD19", "HLADR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mk_lbls = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    arm_specs = [
        ("n148_cnxb_ens3 [lin]", "ConvNeXt-B"),
        ("n150_cyt_ens2 [lin]", "Cytoland ConvNeXtV2"),
        ("n150_dv3_ens2 [lin]", "DINOv3-B ViT"),
        ("n150_dbl_ens2 [lin]", "DinoBloom-B ViT"),
        ("CrossFamily-6 [lin]", "Cross-Family 6-Model Ens."),
    ]
    arm_vals = {lbl: [float(sc.loc[k, c]) for c in mk_cols] for k, lbl in arm_specs}

    # Panel c: CD123 vs CD19 delta from plain linear fine-tuning to channel-drop + FFT calibrated training
    def _mean_markers(runs):
        out = {}
        for m in ("CD123", "CD19", "HLA-DR", "CD56"):
            out[m] = float(np.mean([json.load(open(f"{W}/runs/{r}/result.json"))["final"][f"r/single:{m}"] for r in runs]))
        return out

    diag_specs = [
        ("DINOv3-B ViT", ["n053_dinov3_b_b10", "n053_dinov3_b_b01"], ["n150_dv3_s0_b10", "n150_dv3_s0_b01", "n150_dv3_s1_b10", "n150_dv3_s1_b01"]),
        ("DinoBloom-B ViT", ["n053_dinobloom_b_b10", "n053_dinobloom_b_b01"], ["n150_dbl_s0_b10", "n150_dbl_s0_b01", "n150_dbl_s1_b10", "n150_dbl_s1_b01"]),
        ("Cytoland ConvNeXtV2", ["n053_cytoland_b10", "n053_cytoland_b01"], ["n150_cyt_s0_b10", "n150_cyt_s0_b01", "n150_cyt_s1_b10", "n150_cyt_s1_b01"]),
    ]
    diag_names = [s[0] for s in diag_specs]
    d_cd123 = []
    d_cd19 = []
    for _, old_r, new_r in diag_specs:
        mo, mn = _mean_markers(old_r), _mean_markers(new_r)
        d_cd123.append(mn["CD123"] - mo["CD123"])
        d_cd19.append(mn["CD19"] - mo["CD19"])

    pal_b = pfig.colors(
        [lbl for _, lbl in arm_specs],
        baseline=["ConvNeXt-B"],
        primary="Cross-Family 6-Model Ens.",
        root=ROOT,
        persist=False,
    )
    pal_c = pfig.colors(["CD123", "CD19"], baseline=["CD123"], primary="CD19", root=ROOT, persist=False)
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=96, slide_mm="full", width_ratios=(1.05, 1.30, 0.85))

        cb = pfig.heatmap(
            ax0,
            mat,
            short_fams,
            short_fams,
            cmap=cmap_seq,
            vmin=0.88,
            vmax=1.00,
            label="Residual error r",
            values="{:.2f}",
        )
        ax0.tick_params(axis="x", labelrotation=30)

        x1 = np.arange(len(mk_lbls))
        w1 = 0.155
        for idx, (_, lbl) in enumerate(arm_specs):
            off = (idx - 2.0) * w1
            ax1.bar(x1 + off, arm_vals[lbl], width=w1, color=pal_b[idx], edgecolor="black", linewidth=0.4 * pfig.K, label=lbl)
        ax1.set(ylabel="Cross-draw Pearson r", ylim=(0.20, 0.96), xticks=x1)
        ax1.set_xticklabels(mk_lbls, rotation=28, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=2)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        x2 = np.arange(len(diag_names))
        w2 = 0.34
        ax2.bar(x2 - w2 / 2, d_cd123, width=w2, color=pal_c[0], edgecolor="black", linewidth=0.45 * pfig.K, label="CD123")
        ax2.bar(x2 + w2 / 2, d_cd19, width=w2, color=pal_c[1], edgecolor="black", linewidth=0.45 * pfig.K, label="CD19")
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.set(ylabel="Pearson r shift (aug. vs unaug.)", ylim=(-0.21, 0.06), xticks=x2)
        ax2.set_xticklabels(["DINOv3-B", "DinoBloom-B", "Cytoland"], rotation=22, ha="right")
        ax2.legend(loc="lower right", frameon=False)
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
        stem=str(OUT / "BSCCM_N150_cross_family_foundation"),
        venue="nature",
        fig_no="22",
        source=[str(SC_CSV.relative_to(ROOT)), str(DIV_CSV.relative_to(ROOT))],
        title="Cross-family ViT and ConvNeXtV2 backbones reduce residual correlation to 0.89-0.92, while blind LED channel dropout without SSL presence planes impairs CD123 recovery.",
        claim=(
            f"Calibrated Vision Transformer (DINOv3-B, DinoBloom-B) and ConvNeXtV2 (Cytoland) backbones yield cross-family residual error correlations "
            f"of 0.893-0.923 against SSL ConvNeXt models (vs 0.958-0.975 within ConvNeXt). However, applying random LED channel dropout and cross-slide FFT "
            f"amplitude mixing to backbones lacking SSL missing-channel presence planes reduced CD123 correlation across all three families (DinoBloom-B "
            f"-0.179, Cytoland -0.169, DINOv3-B -0.086), keeping standalone worst-marker r at 0.276-0.321; cross-family ensembling reaches 0.6793 mean "
            f"8-marker r and 0.4960 HLA-DR correlation."
        ),
        method=(
            "Six backbone families evaluated across both held-out BSCCM blood draws (train one draw, evaluate on split 2 of the unseen draw): SSL ConvNeXt-B/L/S, "
            "DINOv3-B, DinoBloom-B, and Cytoland ConvNeXtV2. Residual correlation averages Pearson r of (pred - true) across the 8 single markers."
        ),
        params={
            "Cross-family residual r vs ConvNeXt-B": f"DinoBloom-B {mat[0,4]:.3f}, DINOv3-B {mat[0,3]:.3f}, Cytoland {mat[0,5]:.3f}",
            "Channel-drop + FFT CD123 shift": f"DINOv3-B {d_cd123[0]:+.3f}, DinoBloom-B {d_cd123[1]:+.3f}, Cytoland {d_cd123[2]:+.3f}",
            "Cross-Family 6-Model Ens.": f"worst r={float(sc.loc['CrossFamily-6 [lin]', 'min8']):.4f}, mean 8 r={float(sc.loc['CrossFamily-6 [lin]', 'mean8']):.4f}",
        },
        panels={
            "a": {"legend": "Pairwise residual error correlation heatmap across six distinct backbone architectures.", "why": "Quantifies genuine error diversity between ViT, ConvNeXtV2, and SSL ConvNeXt families."},
            "b": {"legend": "Per-marker cross-draw Pearson r for representative backbone ensembles and their 6-model cross-family combination.", "why": "Localizes the CD123 regression alongside competitive CD56 and HLA-DR performance."},
            "c": {"legend": "Shift in CD123 and CD19 correlation when adding channel dropout and FFT mixing without SSL presence planes.", "why": "Diagnoses the exact regularization failure mode so ViT-Large backbones avoid channel dropout."},
        },
        arrangement="Panel a shows cross-family residual correlation; panel b compares 8-marker alignment across families; panel c isolates the CD123 degradation from channel dropout without presence masks.",
    )
    print("DELIVERED:", OUT / "BSCCM_N150_cross_family_foundation")


if __name__ == "__main__":
    main()
