"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_final_4family_confusion Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n165_n166_scores.csv"
CM_CSV = RES / "BSCCM_n165_n166_confusion.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    specs = [
        ("CrossFam-Clean50 [src-reg+lin]", "Prior Cross-Family Baseline"),
        ("N159+N165 (Conv2) [lin]", "Contrastive ConvNeXt Ens."),
        ("CrossFam-Final-All + Cleanet HLADR", "Final 4-Arch. Super-Ens."),
    ]
    mats, bals, bal3s, prs = [], [], [], []
    for key, _lbl in specs:
        sub = cm[(cm["arm"] == key) & (cm["gate"] == "clean_fov")]
        assert len(sub) == 36, f"Missing clean_fov confusion rows for {key}: {len(sub)}"
        m = 100.0 * sub.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)
        mats.append(m)
        bals.append(100.0 * float(sc.loc[key, "clean_bal"]))
        bal3s.append(100.0 * float(sc.loc[key, "clean_bal3"]))
        prs.append(float(sc.loc[key, "clean_macro_prauc"]))

    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(1, 3, height_mm=86, slide_mm="full")
        for c, (ax, (_, lbl), mat, bal, pr) in enumerate(zip(axes, specs, mats, bals, prs, strict=True)):
            cb = pfig.heatmap(
                ax,
                mat,
                lins if c == 0 else [""] * len(lins),
                lins,
                cmap=cmap_seq,
                vmin=0.0,
                vmax=100.0,
                label="Row %" if c == 2 else None,
                values="{:.0f}",
            )
            if c != 2 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{lbl}\n({bal:.1f}%, PR-AUC {pr:.3f})")
            ax.tick_params(axis="x", labelrotation=28)
            if c == 0:
                ax.set_ylabel("True clean-FOV gated lineage")
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, "abc"[c])
            else:
                ax._pfig_letter = "abc"[c]
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_final_4family_confusion"),
        venue="nature",
        fig_no="28",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Clean-FOV cross-draw six-lineage confusion matrices comparing the prior cross-family baseline, the contrastive ConvNeXt ensemble, and the final four-architecture super-ensemble with HLA-DR prior.",
        claim=(
            f"Adding slide-safe cross-corpus supervised and within-slide hard-negative lymphocyte contrastive learning to FOV-gated ConvNeXt "
            f"cuts NK-cell to T-cell confusion from {mats[0][2,0]:.1f}% in the prior cross-family baseline to {mats[1][2,0]:.1f}% "
            f"and lifts NK recall from {mats[0][2,2]:.1f}% to {mats[1][2,2]:.1f}% on clean field-of-view (FOV) consensus gates "
            f"(B-cell recall {mats[0][1,1]:.1f}% to {mats[1][1,1]:.1f}%, macro PR-AUC {prs[0]:.3f} to {prs[1]:.3f}). Combining all four "
            f"backbone architectures (ConvNeXt-Base, ConvNeXt-Large, SuperBloom-Large, DinoBloom-Large) with the external Cleanet HLA-DR prior "
            f"achieves {bals[2]:.1f}% clean six-lineage balanced accuracy ({bal3s[2]:.1f}% three-way T/B/NK accuracy; T {mats[2][0,0]:.1f}%, "
            f"B {mats[2][1,1]:.1f}%, NK {mats[2][2,2]:.1f}%, macro PR-AUC {prs[2]:.3f})."
        ),
        method=(
            "Row-normalized confusion matrices (%) evaluated on held-out single-stain test cells using FOV-verified consensus gates "
            "(global two-component GMM valley thresholds intersected with within-FOV median residuals on sparse CD3, CD19, CD56, and CD123 slides) "
            "averaged equally across both blood-draw transfer directions without target-draw leakage."
        ),
        params={
            lbl: (
                f"clean bal. acc.={bal:.1f}%, 3-way T/B/NK={b3:.1f}%, PR-AUC={pr:.3f}, "
                f"T={mat[0,0]:.1f}%, B={mat[1,1]:.1f}%, NK={mat[2,2]:.1f}%, NK->T={mat[2,0]:.1f}%"
            )
            for (_, lbl), mat, bal, b3, pr in zip(specs, mats, bals, bal3s, prs, strict=True)
        },
        panels={
            "a": {
                "legend": f"Row-normalized clean-FOV confusion matrix for the Prior Cross-Family Baseline ({bals[0]:.1f}% balanced accuracy, NK recall {mats[0][2,2]:.1f}%, NK->T {mats[0][2,0]:.1f}%).",
                "why": "Establishes the pre-contrastive cross-family reference where almost a third of true NK cells were misclassified as T cells.",
            },
            "b": {
                "legend": f"Row-normalized clean-FOV confusion matrix for the Contrastive ConvNeXt Ensemble ({bals[1]:.1f}% balanced accuracy, NK recall {mats[1][2,2]:.1f}%, NK->T {mats[1][2,0]:.1f}%).",
                "why": "Demonstrates sharp NK->T error reduction and record NK and B-cell recall from slide-safe lymphocyte contrastive learning.",
            },
            "c": {
                "legend": f"Row-normalized clean-FOV confusion matrix for the Final Four-Architecture Super-Ensemble with Cleanet HLA-DR prior ({bals[2]:.1f}% balanced accuracy, macro PR-AUC {prs[2]:.3f}).",
                "why": "Shows the highest overall balanced accuracy across all six WBC lineages together with top macro precision-recall separation.",
            },
        },
        arrangement="Three clean-FOV confusion matrices progress left to right from the prior cross-family baseline (a), through the contrastive ConvNeXt ensemble (b), to the final four-architecture super-ensemble with external HLA-DR prior (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_final_4family_confusion")


if __name__ == "__main__":
    main()
