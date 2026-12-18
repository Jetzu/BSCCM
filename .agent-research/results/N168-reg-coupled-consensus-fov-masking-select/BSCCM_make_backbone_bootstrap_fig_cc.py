"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_backbone_complementarity_and_bootstrap Nature figure (zero internal IDs)."""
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
LIN_CSV = RES / "BSCCM_n168_n170_per_lineage.csv"
BOOT_CSV = RES / "BSCCM_n168_n170_bootstrap.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    lin = pd.read_csv(LIN_CSV)
    boot = pd.read_csv(BOOT_CSV)

    # Panel a: Per-marker Pearson r heatmap across 6 distinct architectures/upgrades
    arms_a = [
        ("n162_s2_cnxl_ens2 [lin]", "ConvNeXt-L"),
        ("n161_s2_sbl_ens2 [lin]", "SuperBloom-L"),
        ("n163_s2_dbl_ens2 [lin]", "DinoBloom-L"),
        ("n159_s2_cnxb_ens2 [lin]", "ConvNeXt-B"),
        ("n168_s2_cnxb_ens2 [lin]", "FOV-Coupled CNN"),
        ("N168+N169 + ViT-All4 [lin]", "Cross-Family Ens."),
    ]
    mk_cols = ["CD19", "HLADR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mk_lbls = ["CD19", "HLA-DR", "CD56", "CD123", "CD45", "CD3", "CD14", "CD16"]
    mat_r = sc.loc[[k for k, _ in arms_a], mk_cols].to_numpy(dtype=float).T

    # Panel b: Clean-FOV per-lineage recall profiles across 5 models
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    arms_b = [
        ("n161_s2_sbl_ens2 [lin]", "SuperBloom-L"),
        ("n163_s2_dbl_ens2 [lin]", "DinoBloom-L"),
        ("n159_s2_cnxb_ens2 [lin]", "ConvNeXt-B"),
        ("n168_s2_cnxb_ens2 [lin]", "FOV-Coupled CNN"),
        ("N168+N169 + ViT-All4 [lin]", "Cross-Family Ens."),
    ]
    rec_lines = {
        lbl: [100.0 * float(lin[(lin["arm"] == k) & (lin["lineage"] == ln)]["rec_clean"].iloc[0]) for ln in lins]
        for k, lbl in arms_b
    }

    # Panel c: Paired 2,000-FOV cluster bootstrap delta matrix (in x1e-2 / percentage points)
    metrics_c = [
        ("min8", "Worst-Marker r (x100)"),
        ("CD19", "CD19 r (x100)"),
        ("CD56", "CD56 r (x100)"),
        ("mean8", "Mean 8-Marker r (x100)"),
        ("bal_clean", "Clean 6-Lin. Bal. (pp)"),
        ("bal3_clean", "Clean T/B/NK (pp)"),
        ("rec_B_raw", "Global B Recall (pp)"),
    ]
    comps = [
        ("N168 S2 vs N159 S2", "FOV-RE vs Prior"),
        ("N169 S2 vs N159 S2", "ViT-Dist vs Prior"),
        ("N169 S2 vs N168 S2", "ViT-Dist vs FOV-RE"),
    ]
    mat_boot = np.zeros((len(metrics_c), len(comps)), dtype=float)
    p_boot = np.zeros((len(metrics_c), len(comps)), dtype=float)
    for ci, (cmp_key, _) in enumerate(comps):
        for ri, (mk, _) in enumerate(metrics_c):
            r = boot[(boot["comparison"] == cmp_key) & (boot["metric"] == mk)].iloc[0]
            mat_boot[ri, ci] = 100.0 * float(r["delta_mean"])
            p_boot[ri, ci] = float(r["p_gt_0"])

    cmap_seq = pfig.cmap("house", kind="sequential")
    cmap_div = pfig.cmap("house", kind="diverging").reversed()
    pal_b = pfig.colors([l for _, l in arms_b], baseline=["SuperBloom-L"], primary="Cross-Family Ens.", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=98, slide_mm="full", width_ratios=(1.18, 1.02, 1.0))
        k = pfig.K

        # Panel a
        pfig.heatmap(
            ax0,
            mat_r,
            mk_lbls,
            [l for _, l in arms_a],
            cmap=cmap_seq,
            vmin=0.35,
            vmax=0.95,
            label="Cross-draw Pearson r",
            values="{:.2f}",
        )
        ax0.tick_params(axis="x", labelrotation=28)

        # Panel b
        x1 = np.arange(len(lins))
        markers = ["^", "s", "o", "D", "*"]
        for idx, (_, lbl) in enumerate(arms_b):
            lw = 1.9 * k if lbl == "Cross-Family Ens." else 1.2 * k
            ms = 6.2 if lbl == "Cross-Family Ens." else 4.2
            ax1.plot(x1, rec_lines[lbl], marker=markers[idx], color=pal_b[idx], linewidth=lw, markersize=ms, label=lbl)
        ax1.set(ylabel="Clean-FOV lineage recall (%)", ylim=(45.0, 115.0), xticks=x1)
        ax1.set_xticklabels(lins, rotation=26, ha="right")
        ax1.legend(loc="upper left", frameon=False, ncol=2)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c: Paired 2,000-FOV cluster bootstrap delta heatmap
        pfig.heatmap(
            ax2,
            mat_boot,
            [ml for _, ml in metrics_c],
            [cl for _, cl in comps],
            cmap=cmap_div,
            vmin=-1.8,
            vmax=1.8,
            label="2,000-FOV bootstrap delta (x100 r / pp)",
            values="{:+.2f}",
        )
        ax2.tick_params(axis="x", labelrotation=28)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    n168_m8 = float(mat_boot[3, 0]) / 100.0
    n168_p = float(p_boot[3, 0])
    n169_m8 = float(mat_boot[3, 1]) / 100.0
    n169_p = float(p_boot[3, 1])
    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_backbone_complementarity_and_bootstrap"),
        venue="nature",
        fig_no="34",
        source=[str(SC_CSV.relative_to(ROOT)), str(LIN_CSV.relative_to(ROOT)), str(BOOT_CSV.relative_to(ROOT))],
        title="Complementary marker and lineage strengths across CNN and ViT architectures plus 2,000-FOV paired bootstrap gains.",
        claim=(
            f"Convolutional SSL encoders excel on single-marker regression correlation (FOV-Coupled CNN mean r={sc.loc['n168_s2_cnxb_ens2 [lin]', 'mean8']:.4f}, "
            f"CD19 r={sc.loc['n168_s2_cnxb_ens2 [lin]', 'CD19']:.4f}), whereas DINOv3 ViT backbones contribute strong T-cell, B-cell, monocyte, and "
            f"Baso/pDC discrimination; combining both families achieves the top clean balanced accuracy ({100.0 * float(sc.loc['N168+N169 + ViT-All4 [lin]', 'clean_bal']):.1f}%) "
            f"and highest HLA-DR ({sc.loc['N168+N169 + ViT-All4 [lin]', 'HLADR']:.4f}) and CD123 ({sc.loc['N168+N169 + ViT-All4 [lin]', 'CD123']:.4f}) alignment. "
            f"In 2,000-FOV paired cluster bootstrapping against the prior CNN baseline, FOV-coupled random effects raise mean8 by "
            f"{n168_m8:+.4f} (P>0={n168_p:.3f}) and ViT logit distillation lifts mean8 by {n169_m8:+.4f} (P>0={n169_p:.3f})."
        ),
        method=(
            "Cross-draw BSCCM metrics for individual two-seed architecture ensembles and the cross-family ensemble without target-draw leakage. "
            "Panel c reports paired 2,000-FOV cluster bootstrap mean differences scaled by 100 (matching percentage points for lineage metrics)."
        ),
        params={
            "FOV-Coupled CNN": f"min8={sc.loc['n168_s2_cnxb_ens2 [lin]', 'min8']:.4f}, mean8={sc.loc['n168_s2_cnxb_ens2 [lin]', 'mean8']:.4f}, clean bal={100.0 * float(sc.loc['n168_s2_cnxb_ens2 [lin]', 'clean_bal']):.1f}%",
            "Cross-Family Ens.": f"min8={sc.loc['N168+N169 + ViT-All4 [lin]', 'min8']:.4f}, mean8={sc.loc['N168+N169 + ViT-All4 [lin]', 'mean8']:.4f}, clean bal={100.0 * float(sc.loc['N168+N169 + ViT-All4 [lin]', 'clean_bal']):.1f}%",
            "Bootstrap Mean8": f"FOV-Coupled {n168_m8:+.4f} (p={n168_p:.3f}), ViT-Distilled {n169_m8:+.4f} (p={n169_p:.3f})",
        },
        panels={
            "a": {
                "legend": "Cross-draw Pearson r across all eight surface markers for four distinct backbone architectures, the FOV-coupled CNN, and the cross-family ensemble.",
                "why": "Reveals why cross-family fusion beats any single architecture across sparse vs abundant targets.",
            },
            "b": {
                "legend": "Clean-FOV per-lineage recall profiles across all six WBC classes highlighting complementary CNN vs ViT strengths.",
                "why": "Shows how ViT trunks boost T/Mono/Neutro/Baso recall while CNN trunks lead NK recall.",
            },
            "c": {
                "legend": "2,000-FOV paired cluster bootstrap mean delta heatmap comparing the two newest CNN training upgrades against the prior CNN baseline.",
                "why": "Provides matched FOV-clustered comparison across single-marker and lineage classification gains.",
            },
        },
        arrangement="Three-panel architecture comparison showing per-marker Pearson r matrix (a), clean-FOV lineage recall profiles (b), and paired 2,000-FOV bootstrap delta matrix (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_backbone_complementarity_and_bootstrap")


if __name__ == "__main__":
    main()
