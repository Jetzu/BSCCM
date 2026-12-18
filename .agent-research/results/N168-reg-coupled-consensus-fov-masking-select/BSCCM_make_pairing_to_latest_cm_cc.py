"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_pairing_to_latest_confusion Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES_PAIR = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
RES_NEW = ROOT / ".agent-research/results/N168-reg-coupled-consensus-fov-masking-select"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SC_PAIR = RES_PAIR / "BSCCM_n145_bsccm_scores.csv"
CM_PAIR = RES_PAIR / "BSCCM_n145_bsccm_confusion.csv"
SC_NEW = RES_NEW / "BSCCM_n168_n170_scores.csv"
CM_NEW = RES_NEW / "BSCCM_n168_n170_confusion.csv"


def _load_pair_cm(df: pd.DataFrame, arm: str, lins: list[str]) -> np.ndarray:
    sub = df[(df["arm"] == arm) & (df["split"] == "summed")]
    mat = sub.pivot(index="truth", columns="predicted", values="row_pct").loc[lins, lins].to_numpy(dtype=float)
    assert mat.shape == (len(lins), len(lins))
    return mat


def _load_new_cm(df: pd.DataFrame, arm: str, lins: list[str], gate: str = "global") -> np.ndarray:
    sub = df[(df["arm"] == arm) & (df["gate"] == gate)]
    assert len(sub) == 36, f"Expected 36 rows for {arm}/{gate}, got {len(sub)}"
    return 100.0 * sub.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)


def main():
    sc_pair = pd.read_csv(SC_PAIR).set_index("arm")
    cm_pair = pd.read_csv(CM_PAIR)
    sc_new = pd.read_csv(SC_NEW).set_index("arm")
    cm_new = pd.read_csv(CM_NEW)

    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    mats = [
        _load_pair_cm(cm_pair, "bag1", lins),
        _load_pair_cm(cm_pair, "bagfov", lins),
        _load_pair_cm(cm_pair, "b1disjoint", lins),
        _load_new_cm(cm_new, "N159 + N170 (Conv+ViTtok) [lin]", lins, gate="clean_fov"),
    ]
    bals = [
        100.0 * float(sc_pair.loc["bag1", "helma_rec_sum"]),
        100.0 * float(sc_pair.loc["bagfov", "helma_rec_sum"]),
        100.0 * float(sc_pair.loc["b1disjoint", "helma_rec_sum"]),
        100.0 * float(sc_new.loc["N159 + N170 (Conv+ViTtok) [lin]", "clean_bal"]),
    ]
    labels = [
        "Paired (1:1)\nBaseline (Global)",
        "Unpaired 1:1\nFOV Bags (Global)",
        "Unpaired\nNot 1:1 (Global)",
        "Newest FOV-Coupled\n+ ViT (Clean FOV)",
    ]

    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(1, 4, height_mm=80, slide_mm="full")
        for c, (ax, lbl, mat, bal) in enumerate(zip(axes, labels, mats, bals, strict=True)):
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
            ax.set_xlabel(f"{lbl}\n({bal:.1f}% bal. acc.)")
            ax.tick_params(axis="x", labelrotation=32)
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, "abcd"[c])
            else:
                ax._pfig_letter = "abcd"[c]
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_pairing_to_latest_confusion"),
        venue="nature",
        fig_no="30",
        source=[
            str(SC_PAIR.relative_to(ROOT)),
            str(CM_PAIR.relative_to(ROOT)),
            str(SC_NEW.relative_to(ROOT)),
            str(CM_NEW.relative_to(ROOT)),
        ],
        title="Cross-draw six-lineage confusion matrices comparing global pairing regimes with the newest cross-family model under clean-FOV gates.",
        claim=(
            f"Evaluating held-out single-stain gates under matched blood-draw transfer shows that losing explicit 1:1 cell pairing via "
            f"field-of-view bags (~8 cells per bag) modestly lowers six-lineage balanced accuracy from {bals[0]:.1f}% (1:1 paired baseline) "
            f"to {bals[1]:.1f}%, whereas unpaired and non-1:1 disjoint halves collapse to {bals[2]:.1f}% due to single-antibody slide confounds. "
            f"On clean-FOV consensus gates removing spiked-FOV neutrophil labeling artifacts, the newest FOV-coupled cross-family ensemble reaches "
            f"{bals[3]:.1f}% balanced accuracy (three-way T/B/NK accuracy {100.0 * float(sc_new.loc['N159 + N170 (Conv+ViTtok) [lin]', 'clean_bal3']):.1f}%, "
            f"B recall {mats[3][1,1]:.1f}%, T recall {mats[3][0,0]:.1f}%, NK recall {mats[3][2,2]:.1f}%), with B-to-neutrophil confusion "
            f"falling from {100.0 * float(cm_new[(cm_new['arm']=='N159 + N170 (Conv+ViTtok) [lin]')&(cm_new['gate']=='global')&(cm_new['true']=='B')&(cm_new['pred']=='Neutro')]['recall'].iloc[0]):.1f}% to {mats[3][1,4]:.1f}%."
        ),
        method=(
            "Row-normalized confusion matrices (%) evaluated on held-out blood draws across all six BSCCM WBC lineages without target-draw leakage. "
            "Panels a-c compare 1:1 paired bag supervision, unpaired 1:1 FOV-bag supervision (~8 cells/bag), and unpaired not-1:1 disjoint cell sets "
            "under global two-component GMM valley gates; panel d evaluates the newest cross-family FOV-coupled + ViT fusion ensemble under "
            "clean-FOV consensus gates (global threshold intersected with within-FOV residual threshold on sparse slides)."
        ),
        params={
            "Paired (1:1) Baseline (Global)": f"bal. acc.={bals[0]:.1f}%, T={mats[0][0,0]:.1f}%, B={mats[0][1,1]:.1f}%, NK={mats[0][2,2]:.1f}%",
            "Unpaired 1:1 FOV Bags (Global)": f"bal. acc.={bals[1]:.1f}%, T={mats[1][0,0]:.1f}%, B={mats[1][1,1]:.1f}%, NK={mats[1][2,2]:.1f}%",
            "Unpaired Not 1:1 (Global)": f"bal. acc.={bals[2]:.1f}%, collapsed toward majority Neutro column ({mats[2][0,4]:.1f}% of T)",
            "Newest FOV-Coupled + ViT (Clean FOV)": (
                f"clean bal. acc.={bals[3]:.1f}%, T/B/NK={100.0 * float(sc_new.loc['N159 + N170 (Conv+ViTtok) [lin]', 'clean_bal3']):.1f}%, "
                f"T={mats[3][0,0]:.1f}%, B={mats[3][1,1]:.1f}%, B->Neutro={mats[3][1,4]:.1f}%, NK={mats[3][2,2]:.1f}%, Mono={mats[3][3,3]:.1f}%, Neutro={mats[3][4,4]:.1f}%"
            ),
        },
        panels={
            "a": {
                "legend": f"Paired 1:1 baseline six-lineage confusion matrix on global gates ({bals[0]:.1f}% balanced accuracy; B {mats[0][1,1]:.1f}%, B->Neutro {mats[0][1,4]:.1f}%).",
                "why": "Establishes the matched 1:1 cell-level supervision reference on global BSCCM gates.",
            },
            "b": {
                "legend": f"Unpaired 1:1 bag supervision using field-of-view bags of ~8 cells on global gates ({bals[1]:.1f}% balanced accuracy; Neutro {mats[1][4,4]:.1f}%, Mono {mats[1][3,3]:.1f}%).",
                "why": "Demonstrates that label-free morphology preserves strong 1:1 alignment even when markers are observed only at the ~8-cell bag level.",
            },
            "c": {
                "legend": f"Unpaired not-1:1 disjoint-half training on global gates ({bals[2]:.1f}% balanced accuracy).",
                "why": "Illustrates failure when cell sets are both unpaired and unmatched in composition on single-marker slides.",
            },
            "d": {
                "legend": f"Newest FOV-coupled + ViT cross-family ensemble evaluated on clean-FOV consensus gates ({bals[3]:.1f}% balanced accuracy; B {mats[3][1,1]:.1f}%, B->Neutro {mats[3][1,4]:.1f}%, NK {mats[3][2,2]:.1f}%).",
                "why": "Shows how consensus FOV gating eliminates false B-to-neutrophil slide-background errors while preserving top cross-family lineage accuracy.",
            },
        },
        arrangement="Four six-lineage confusion matrices compare global paired 1:1 (a), global unpaired 1:1 FOV-bag (b), global unpaired non-1:1 disjoint (c), and newest cross-family FOV-coupled + ViT fusion under clean-FOV gates (d) left to right.",
    )
    print("DELIVERED:", OUT / "BSCCM_pairing_to_latest_confusion")


if __name__ == "__main__":
    main()
