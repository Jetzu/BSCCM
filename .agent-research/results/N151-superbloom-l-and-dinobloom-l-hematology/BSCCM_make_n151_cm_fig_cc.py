"""Origin: cc (Claude Code, 2026-12-14) - Deliver BSCCM_N151_superbloom_confusion_matrices figure (zero internal IDs)."""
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
CM_CSV = RES / "BSCCM_n151_confusion.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    specs = [
        ("n151_dbl_ens2", "lin", "DinoBloom-L"),
        ("n151_sbl_ens2", "lin", "SuperBloom-L"),
        ("n151_sbl_mc_ens2", "lin", "SuperBloom-L MC"),
        ("ConvNeXt3 + SBL (50/50)", "lin", "ConvNeXt+SuperBloom"),
    ]
    mats = []
    bals = []
    for base_arm, hk, _lbl in specs:
        sub = cm[(cm["arm"] == base_arm) & (cm["head"] == hk)]
        m = 100.0 * sub.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)
        mats.append(m)
        key = f"{base_arm} [{hk}]"
        bals.append(100.0 * float(sc.loc[key, "bal_raw"]))

    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(1, 4, height_mm=80, slide_mm="full")
        for c, (ax, (_, _, lbl), mat, bal) in enumerate(zip(axes, specs, mats, bals, strict=True)):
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
            ax.set_xlabel(f"{lbl} ({bal:.1f}%)")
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
        stem=str(OUT / "BSCCM_N151_superbloom_confusion_matrices"),
        venue="nature",
        fig_no="24",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="Cross-draw six-lineage confusion matrices for DinoBloom-L, SuperBloom-L, Multi-Corpus SuperBloom-L, and the ConvNeXt + SuperBloom-L ensemble.",
        claim=(
            f"Without target-draw calibration, hematology ViT-Large models recover 40.8%-45.4% Baso/pDC recall and 34.5%-40.8% B-cell recall "
            f"(DinoBloom-L {bals[0]:.1f}%, SuperBloom-L {bals[1]:.1f}%, Multi-Corpus SuperBloom-L {bals[2]:.1f}% balanced accuracy), while combining "
            f"ConvNeXt and SuperBloom-L lifts B-cell recall to 45.8%, Baso/pDC recall to 45.4%, and six-lineage balanced accuracy to {bals[3]:.1f}%."
        ),
        method=(
            "Row-normalized confusion matrices (%) evaluated on held-out split-2 cells averaged across both BSCCM blood-draw directions using uncalibrated "
            "argmax over six multi-label lineage head logits."
        ),
        params={lbl: f"bal. acc.={bal:.1f}%, B={mat[1,1]:.1f}%, Baso/pDC={mat[5,5]:.1f}%" for (_, _, lbl), mat, bal in zip(specs, mats, bals)},
        panels={
            "abcd"[i]: {
                "legend": f"Row-normalised cross-draw confusion matrix for {specs[i][2]} (balanced accuracy {bals[i]:.1f}%).",
                "why": f"Shows per-lineage recall and cross-lineage error distribution for {specs[i][2]}.",
            }
            for i in range(4)
        },
        arrangement="Four horizontal panels compare standalone DinoBloom-L (a), SuperBloom-L (b), Multi-Corpus SuperBloom-L (c), and the ConvNeXt + SuperBloom-L 50/50 ensemble (d).",
    )
    print("DELIVERED:", OUT / "BSCCM_N151_superbloom_confusion_matrices")


if __name__ == "__main__":
    main()
