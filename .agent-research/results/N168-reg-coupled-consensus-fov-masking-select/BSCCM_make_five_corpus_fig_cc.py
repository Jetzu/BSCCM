"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_five_corpus_generalization Nature figure (zero internal IDs)."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES_NEW = ROOT / ".agent-research/results/N168-reg-coupled-consensus-fov-masking-select"
RES_EXT1 = Path(glob.glob(str(ROOT / ".agent-research/results/N159-*"))[0])
RES_PAIR = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

EXT1_CSV = RES_EXT1 / "BSCCM_n159_n164_external.csv"
EXT2_CSV = RES_NEW / "BSCCM_n168_n170_external.csv"
SC_CSV = RES_NEW / "BSCCM_n168_n170_scores.csv"
B2_CSV = RES_PAIR / "BSCCM_n145_b2_summary.csv"


def main():
    ext1 = pd.read_csv(EXT1_CSV).set_index("prefix")
    ext2 = pd.read_csv(EXT2_CSV).set_index("prefix")
    sc = pd.read_csv(SC_CSV).set_index("arm")
    b2 = pd.read_csv(B2_CSV).set_index("arm")

    # 4 Backbone families with complete coverage across all 5 corpora (Stage 1 for external, Stage 2 for BSCCM)
    fams = [
        ("ConvNeXt-Base", "n164_s1_cnxb", ext1, "n164_s2_cnxb_ens2 [lin]"),
        ("ConvNeXt-Large", "n162_s1_cnxl", ext1, "n162_s2_cnxl_ens2 [lin]"),
        ("SuperBloom-L", "n166_s1_sbl", ext2, "n166_s2_sbl_ens2 [lin]"),
        ("DinoBloom-L", "n163_s1_dbl_lymph", ext1, "n163_s2_dbl_ens2 [lin]"),
    ]

    # Panel a: Continuous marker correlation across 3 fluorescence instruments
    inst_lbls = ["BSCCM (8 mk)", "S-BIAD452 (9 mk)", "Cleanet (7 mk)"]
    a_vals = {
        nm: [
            float(sc.loc[s2_k, "mean8"]),
            float(edf.loc[s1_k, "SBIAD452_r9"]),
            float(edf.loc[s1_k, "Cleanet_r7"]),
        ]
        for nm, s1_k, edf, s2_k in fams
    }

    # Panel b: Unseen-donor / cross-draw lineage balanced accuracy across all 5 corpora (%)
    corp_lbls = ["BSCCM (6)", "S-BIAD452 (5)", "Cleanet (5)", "LymphoMNIST", "BBBC045"]
    b_vals = {
        nm: [
            100.0 * float(sc.loc[s2_k, "clean_bal"]),
            100.0 * float(edf.loc[s1_k, "SBIAD452_5lin"]),
            100.0 * float(edf.loc[s1_k, "Cleanet_5lin"]),
            100.0 * float(edf.loc[s1_k, "LymphoMNIST_TB"]),
            100.0 * float(edf.loc[s1_k, "BBBC045_4lin"]),
        ]
        for nm, s1_k, edf, s2_k in fams
    }

    # Panel c: S-BIAD452 LODO per-marker recovery across paired vs unpaired shifted-aliquot regimes
    s_mks = ["CD15", "CD45", "CD3", "Siglec8", "CD14", "CD4", "CD19", "CD56", "CD8"]
    c_arms = [
        ("paired", "Paired (1:1)"),
        ("k1", "Unpaired Const. (K=1)"),
        ("k16", "Unpaired Shifted (K=16)"),
        ("k16_a5", "Unpaired K=16 + 5% Anchor"),
    ]
    c_vals = {lbl: [float(b2.loc[ak, f"r_{m}"]) for m in s_mks] for ak, lbl in c_arms}

    pal_f = pfig.colors([f[0] for f in fams], baseline=["ConvNeXt-Large"], primary="DinoBloom-L", root=ROOT, persist=False)
    pal_c = pfig.colors([l for _, l in c_arms], baseline=["Unpaired Const. (K=1)"], primary="Unpaired K=16 + 5% Anchor", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=98, slide_mm="full", width_ratios=(0.95, 1.15, 1.15))
        k = pfig.K

        # Panel a
        x0 = np.arange(len(inst_lbls))
        w0 = 0.19
        for idx, (nm, _, _, _) in enumerate(fams):
            off = (idx - 1.5) * w0
            ax0.bar(x0 + off, a_vals[nm], width=w0, color=pal_f[idx], edgecolor="black", linewidth=0.4 * k, label=nm)
        ax0.set(ylabel="Held-out mean marker r", ylim=(0.30, 0.96), xticks=x0)
        ax0.set_xticklabels(inst_lbls, rotation=24, ha="right")
        ax0.legend(loc="upper right", frameon=False)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        x1 = np.arange(len(corp_lbls))
        w1 = 0.19
        for idx, (nm, _, _, _) in enumerate(fams):
            off = (idx - 1.5) * w1
            ax1.bar(x1 + off, b_vals[nm], width=w1, color=pal_f[idx], edgecolor="black", linewidth=0.4 * k, label=nm)
        ax1.set(ylabel="Held-out balanced accuracy (%)", ylim=(30.0, 118.0), xticks=x1)
        ax1.set_xticklabels(corp_lbls, rotation=24, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=2)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        x2 = np.arange(len(s_mks))
        styles = ["-o", ":s", "--^", "-D"]
        for idx, (_, lbl) in enumerate(c_arms):
            ax2.plot(x2, c_vals[lbl], styles[idx], color=pal_c[idx], linewidth=1.4 * k, markersize=4.4, label=lbl)
        ax2.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.8 * k)
        ax2.set(ylabel="Unseen-donor Pearson r", ylim=(-0.10, 1.15), xticks=x2)
        ax2.set_xticklabels(s_mks, rotation=28, ha="right")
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
        stem=str(OUT / "BSCCM_five_corpus_generalization"),
        venue="nature",
        fig_no="35",
        source=[
            str(EXT1_CSV.relative_to(ROOT)),
            str(EXT2_CSV.relative_to(ROOT)),
            str(SC_CSV.relative_to(ROOT)),
            str(B2_CSV.relative_to(ROOT)),
        ],
        title="Cross-instrument marker alignment, five-corpus lineage accuracy, and shifted-aliquot marker recovery without 1:1 pairing.",
        claim=(
            f"Shared-latent models trained jointly across five open cytometry corpora generalize across instruments and unseen donors: "
            f"on held-out imaging flow cytometry (S-BIAD452), ConvNeXt-Base and DinoBloom-L reach r={a_vals['ConvNeXt-Base'][1]:.3f} and "
            f"r={a_vals['DinoBloom-L'][1]:.3f} across nine markers, while DinoBloom-L and SuperBloom-L achieve {b_vals['DinoBloom-L'][3]:.1f}% and "
            f"{b_vals['SuperBloom-L'][3]:.1f}% T-vs-B accuracy on LymphoMNIST and {b_vals['DinoBloom-L'][4]:.1f}% / {b_vals['SuperBloom-L'][4]:.1f}% "
            f"on four-class BBBC045. On S-BIAD452 leave-one-donor-out evaluation, shifting cohort proportions across K=16 unpaired aliquots rescues "
            f"marker correlation from {b2.loc['k1', 'macro_r']:.3f} (constant mix) to {b2.loc['k16', 'macro_r']:.3f}, and adding 5% paired anchors restores "
            f"nine-marker correlation to {b2.loc['k16_a5', 'macro_r']:.3f}."
        ),
        method=(
            "Cross-draw and leave-one-donor-out evaluation strictly holding out target blood draws (BSCCM) and target donors (S-BIAD452 sample2, "
            "Cleanet HD BM 2, LymphoMNIST test split, BBBC045 held-out donor). Stage-1 multi-corpus models are evaluated directly on external "
            "benchmarks before Stage-2 BSCCM specialization; panel c evaluates unpaired non-1:1 bag matching on S-BIAD452."
        ),
        params={
            "Imaging Flow Cytometry": f"ConvNeXt-Base r={a_vals['ConvNeXt-Base'][1]:.3f}, DinoBloom-L r={a_vals['DinoBloom-L'][1]:.3f}, 5-lin={b_vals['DinoBloom-L'][1]:.1f}%",
            "LymphoMNIST & BBBC045": f"DinoBloom-L T/B={b_vals['DinoBloom-L'][3]:.1f}%, BBBC045={b_vals['DinoBloom-L'][4]:.1f}%; SuperBloom-L T/B={b_vals['SuperBloom-L'][3]:.1f}%, BBBC045={b_vals['SuperBloom-L'][4]:.1f}%",
            "Not-1:1 Aliquot Recovery": f"K=1 r={b2.loc['k1', 'macro_r']:.3f} -> K=16 r={b2.loc['k16', 'macro_r']:.3f} -> K=16+5% r={b2.loc['k16_a5', 'macro_r']:.3f} (Paired={b2.loc['paired', 'macro_r']:.3f})",
        },
        panels={
            "a": {
                "legend": "Held-out continuous marker Pearson r across three imaging modalities comparing four shared-latent backbone families.",
                "why": "Shows consistent marker alignment across LED microscopy, imaging flow cytometry, and spectral imaging cytometry.",
            },
            "b": {
                "legend": "Held-out lineage balanced accuracy (%) across all five open datasets for the same four backbone families.",
                "why": "Confirms high cross-corpus classification transfer alongside ViT leadership on LymphoMNIST T/B and Cleanet cytometry.",
            },
            "c": {
                "legend": "Leave-one-donor-out Pearson r across nine imaging-flow markers comparing 1:1 pairing against unpaired constant-mix, shifted-aliquot, and 5%-anchored training.",
                "why": "Reveals per-marker recovery under composition shifts without paired single-cell measurements.",
            },
        },
        arrangement="Three-panel cross-corpus generalization suite spanning three continuous-marker platforms (a), five lineage classification datasets (b), and per-marker non-1:1 recovery (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_five_corpus_generalization")


if __name__ == "__main__":
    main()
