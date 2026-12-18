"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_old_vs_new_fov_cleaning_confusion Nature figure (zero internal IDs)."""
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
CM_CSV = RES / "BSCCM_n168_n170_confusion.csv"


def _load_cm(cm: pd.DataFrame, arm: str, gate: str, lins: list[str]) -> np.ndarray:
    sub = cm[(cm["arm"] == arm) & (cm["gate"] == gate)]
    assert len(sub) == 36, f"Expected 36 rows for {arm}/{gate}, got {len(sub)}"
    return 100.0 * sub.pivot(index="true", columns="pred", values="recall").loc[lins, lins].to_numpy(dtype=float)


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")
    cm = pd.read_csv(CM_CSV)
    lins = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

    old_arm = "E14-wcls0 [reg]"
    new_arm = "N159 + N170 (Conv+ViTtok) [lin]"

    specs = [
        (0, 0, old_arm, "global", "bal", "bal3", "Old Approach — Raw Global FOV"),
        (0, 1, old_arm, "clean_fov", "clean_bal", "clean_bal3", "Old Approach — Cleaned FOV"),
        (1, 0, new_arm, "global", "bal", "bal3", "New Approach — Raw Global FOV"),
        (1, 1, new_arm, "clean_fov", "clean_bal", "clean_bal3", "New Approach — Cleaned FOV"),
    ]
    mats = [_load_cm(cm, arm, gate, lins) for _, _, arm, gate, _, _, _ in specs]
    bals = [100.0 * float(sc.loc[arm, kb]) for _, _, arm, _, kb, _, _ in specs]
    bal3s = [100.0 * float(sc.loc[arm, kb3]) for _, _, arm, _, _, kb3, _ in specs]

    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(2, 2, height_mm=162, slide_mm="full")
        for idx, (r, c, _, _, _, _, title_lbl) in enumerate(specs):
            ax = axes[r, c]
            cb = pfig.heatmap(
                ax,
                mats[idx],
                lins if c == 0 else [""] * len(lins),
                lins,
                cmap=cmap_seq,
                vmin=0.0,
                vmax=100.0,
                label="Row %" if c == 1 else None,
                values="{:.0f}",
            )
            if c != 1 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{title_lbl}\n({bals[idx]:.1f}% bal., {bal3s[idx]:.1f}% T/B/NK)")
            ax.tick_params(axis="x", labelrotation=26)
            if c == 0:
                ax.set_ylabel("True gated lineage")
            lt = "abcd"[idx]
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_old_vs_new_fov_cleaning_confusion"),
        venue="nature",
        fig_no="37",
        source=[str(SC_CSV.relative_to(ROOT)), str(CM_CSV.relative_to(ROOT))],
        title="2x2 comparison of old regression baseline versus newest cross-family model before and after field-of-view consensus gating.",
        claim=(
            f"Comparing the old regression baseline (top row) against the newest cross-family FOV-coupled model (bottom row) across raw global "
            f"gates (left column) and clean-FOV consensus gates (right column) separates model gains from labeling artifacts. Moving from old to new "
            f"raises global six-lineage balanced accuracy from {bals[0]:.1f}% to {bals[2]:.1f}% (B recall {mats[0][1,1]:.1f}%-> {mats[2][1,1]:.1f}%, "
            f"NK recall {mats[0][2,2]:.1f}%-> {mats[2][2,2]:.1f}%) and clean-FOV balanced accuracy from {bals[1]:.1f}% to {bals[3]:.1f}% "
            f"(B recall {mats[1][1,1]:.1f}%-> {mats[3][1,1]:.1f}%, 3-way T/B/NK {bal3s[1]:.1f}%-> {bal3s[3]:.1f}%). Simultaneously, switching from "
            f"raw global thresholds to clean-FOV gates cuts spurious B-to-neutrophil assignments from {mats[2][1,4]:.1f}% down to {mats[3][1,4]:.1f}%."
        ),
        method=(
            "Row-normalized six-lineage confusion matrices (%) on held-out BSCCM blood draws without target-draw leakage. Global gates apply two-component "
            "GMM valley thresholds per single-stain slide; cleaned FOV gates intersect global thresholds with within-FOV median residual thresholds "
            "(for FOVs with >= 3 cells) on sparse CD3, CD19, CD56, and CD123 slides."
        ),
        params={
            "Old Raw Global FOV": f"bal={bals[0]:.1f}%, T/B/NK={bal3s[0]:.1f}%, B={mats[0][1,1]:.1f}%, B->Neutro={mats[0][1,4]:.1f}%, NK={mats[0][2,2]:.1f}%",
            "Old Cleaned FOV": f"bal={bals[1]:.1f}%, T/B/NK={bal3s[1]:.1f}%, B={mats[1][1,1]:.1f}%, B->Neutro={mats[1][1,4]:.1f}%, NK={mats[1][2,2]:.1f}%",
            "New Raw Global FOV": f"bal={bals[2]:.1f}%, T/B/NK={bal3s[2]:.1f}%, B={mats[2][1,1]:.1f}%, B->Neutro={mats[2][1,4]:.1f}%, NK={mats[2][2,2]:.1f}%",
            "New Cleaned FOV": f"bal={bals[3]:.1f}%, T/B/NK={bal3s[3]:.1f}%, B={mats[3][1,1]:.1f}%, B->Neutro={mats[3][1,4]:.1f}%, NK={mats[3][2,2]:.1f}%",
        },
        panels={
            "a": {
                "legend": f"Old baseline on raw global gates ({bals[0]:.1f}% balanced accuracy, B {mats[0][1,1]:.1f}%, B->Neutro {mats[0][1,4]:.1f}%).",
                "why": "Shows the original regression baseline under raw global thresholds.",
            },
            "b": {
                "legend": f"Old baseline on cleaned FOV gates ({bals[1]:.1f}% balanced accuracy, B {mats[1][1,1]:.1f}%, B->Neutro {mats[1][1,4]:.1f}%).",
                "why": "Isolates how much FOV background cleaning alone helps without model upgrades.",
            },
            "c": {
                "legend": f"Newest cross-family model on raw global gates ({bals[2]:.1f}% balanced accuracy, B {mats[2][1,1]:.1f}%, B->Neutro {mats[2][1,4]:.1f}%).",
                "why": f"Shows genuine cross-draw model improvements even on uncleaned global gates, while exposing why {mats[2][1,4]:.1f}% B->Neutro persists there.",
            },
            "d": {
                "legend": f"Newest cross-family model on cleaned FOV gates ({bals[3]:.1f}% balanced accuracy, B {mats[3][1,1]:.1f}%, B->Neutro {mats[3][1,4]:.1f}%).",
                "why": "Demonstrates the additive synergy of FOV-coupled multi-corpus training plus clean-FOV gating.",
            },
        },
        arrangement="Two-by-two grid with old regression baseline on top (a, b) vs. newest cross-family model on bottom (c, d), and raw global FOV gates on the left (a, c) vs. cleaned FOV gates on the right (b, d).",
    )
    print("DELIVERED:", OUT / "BSCCM_old_vs_new_fov_cleaning_confusion")


if __name__ == "__main__":
    main()
