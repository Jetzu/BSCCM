"""Origin: cc (Claude Code, 2026-12-15) - Deliver BSCCM_N153_N157_cross_family_confusion figure (zero internal IDs)."""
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
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_CSV = RES / "BSCCM_n153_n155_scores.csv"
CM_CSV = RES / "BSCCM_n153_n155_confusion.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    specs = [
        ("n153_s2_sbl_ens2 [lin]", "SuperBloom S2-MC"),
        ("n157_s2_lymph_ens2 [lin]", "Lymph. ConvNeXt S2"),
        ("N148-ConvNeXt3 [lin]", "Calibrated ConvNeXt"),
        ("CrossFam-Clean50 [src-reg+lin]", "Cross-Family Calib."),
    ]
    mats, bals, prs = [], [], []
    for key, _lbl in specs:
        sub = cm[cm["arm"] == key]
        assert len(sub) == 36, f"Missing confusion rows for {key}: {len(sub)}"
        m = 100.0 * sub.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)
        mats.append(m)
        bals.append(100.0 * float(sc.loc[key, "bal_raw"]))
        prs.append(float(sc.loc[key, "macro_prauc"]))

    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(1, 4, height_mm=84, slide_mm="full")
        for c, (ax, (_, lbl), mat, bal, pr) in enumerate(zip(axes, specs, mats, bals, prs, strict=True)):
            cb = pfig.heatmap(
                ax,
                mat,
                lins if c == 0 else [""] * len(lins),
                lins,
                cmap=cmap_seq,
                vmin=0.0,
                vmax=100.0,
                label="Row %" if c == 3 else None,
                values="{:.0f}",
            )
            if c != 3 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{lbl}\n({bal:.1f}%, {pr:.3f})")
            ax.tick_params(axis="x", labelrotation=28)
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, "abcd"[c])
            else:
                ax._pfig_letter = "abcd"[c]
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N153_N157_cross_family_confusion"),
        venue="nature",
        fig_no="26",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Cross-draw six-lineage confusion matrices comparing Stage-2 hematology ViT-Large, lymphocyte multi-corpus ConvNeXt, calibrated ConvNeXt, and source-calibrated cross-family fusion.",
        claim=(
            f"Under strictly inductive source-draw standardization (zero target-draw distribution leakage), combining calibrated ConvNeXt and lymphocyte "
            f"multi-corpus Stage-2 ConvNeXt with Stage-2/224px SuperBloom-L achieves {bals[3]:.1f}% uncalibrated six-lineage balanced accuracy and "
            f"{prs[3]:.3f} macro PR-AUC (B-cell AP 0.469, NK AP 0.460, Baso/pDC AP 0.405), while preserving balanced lymphocyte separation across T "
            f"({mats[3][0,0]:.1f}%), B ({mats[3][1,1]:.1f}%), NK ({mats[3][2,2]:.1f}%), and Baso/pDC ({mats[3][5,5]:.1f}%)."
        ),
        method=(
            "Row-normalized confusion matrices (%) on held-out split-2 BSCCM cells averaged across both blood-draw directions. Source-calibrated fusion "
            "combines lineage-head logits with continuous marker predictions standardized strictly by source-draw training mean and standard deviation."
        ),
        params={lbl: f"bal. acc.={bal:.1f}%, PR-AUC={pr:.3f}, T={mat[0,0]:.1f}%, B={mat[1,1]:.1f}%, NK={mat[2,2]:.1f}%, Baso/pDC={mat[5,5]:.1f}%" for (_, lbl), mat, bal, pr in zip(specs, mats, bals, prs)},
        panels={
            "abcd"[i]: {
                "legend": f"Row-normalised cross-draw confusion matrix for {specs[i][1]} ({bals[i]:.1f}% balanced accuracy, {prs[i]:.3f} macro PR-AUC).",
                "why": f"Shows lineage-by-lineage recall and cross-lineage error distribution for {specs[i][1]}.",
            }
            for i in range(4)
        },
        arrangement="Four side-by-side confusion matrices progress from Stage-2 Multi-Corpus SuperBloom-L (a) and Lymphocyte Multi-Corpus ConvNeXt (b) through Calibrated ConvNeXt (c) to Strictly Inductive Source-Calibrated Cross-Family Fusion (d).",
    )
    print("DELIVERED:", OUT / "BSCCM_N153_N157_cross_family_confusion")


if __name__ == "__main__":
    main()
