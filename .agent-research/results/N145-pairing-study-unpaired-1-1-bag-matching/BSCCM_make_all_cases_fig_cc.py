"""Origin: cc (Claude Code, 2026-12-13) - Unified 1-figure overview across all pairing cases and confusion matrices.
Purpose: Deliver BSCCM_all_pairing_cases_summary to /p/home/jusers/gerstung1/jureca/BSCCM_figures/:
  - Panel a: BSCCM (1:1 unpaired bags & constant-mix disjoint halves) Mean 8-marker r and 6-lineage recall.
  - Panel b: S-BIAD452 (Not 1:1 & unpaired, 3 unseen donors) Mean 9-marker r and 5-lineage balanced accuracy.
  - Panels c-d: BSCCM 6x6 confusion matrices for 1:1 Unpaired FOV (~8 cells) vs Not 1:1 Constant mix.
  - Panels e-f: S-BIAD452 5x5 confusion matrices for Not 1:1 Varied (K=16, 0% paired) vs K=16 + 5% paired anchors.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

BSCCM_SC = RES / "BSCCM_n145_bsccm_scores.csv"
BSCCM_CM = RES / "BSCCM_n145_bsccm_confusion.csv"
B2_SC = RES / "BSCCM_n145_b2_summary.csv"
B2_CM = RES / "BSCCM_n145_b2_cm5.csv"

LIN6 = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
LIN5 = ["T", "B", "NK", "Mono", "Neutro"]


def _load_cm(df, col_arm, arm, lin_order, val_col="row_pct", tcol="true", pcol="pred"):
    sub = df[df[col_arm] == arm]
    M = np.zeros((len(lin_order), len(lin_order)), dtype=float)
    for i, t in enumerate(lin_order):
        for j, p in enumerate(lin_order):
            v = sub[(sub[tcol] == t) & (sub[pcol] == p)][val_col]
            M[i, j] = float(v.iloc[0]) if len(v) else np.nan
    return M


def main():
    sc_a = pd.read_csv(BSCCM_SC).set_index("arm")
    cm_a = pd.read_csv(BSCCM_CM)
    cm_a = cm_a[cm_a["split"] == "summed"].copy()
    sc_b = pd.read_csv(B2_SC).set_index("arm")
    cm_b = pd.read_csv(B2_CM)

    # Panel a: 5 BSCCM cases
    a_arms = ["bag1", "bagfov", "bag64", "bagslide", "b1disjoint"]
    a_lbls = ["Paired\n(1:1)", "1:1 Unp.\nFOV (~8)", "1:1 Unp.\nBag (64)", "1:1 Unp.\nSlide", "Not 1:1\nConst."]
    a_r = np.array([float(sc_a.loc[k, "mean8"]) for k in a_arms])
    a_rec = np.array([float(sc_a.loc[k, "helma_rec_sum"]) for k in a_arms])

    # Panel b: 5 S-BIAD452 LODO cases
    b_arms = ["paired", "k1", "k16", "k16_a1", "k16_a5"]
    b_lbls = ["Paired\n(1:1)", "Not 1:1\nConst. K=1", "Not 1:1\nVaried K=16", "K=16\n+1% pair", "K=16\n+5% pair"]
    b_r = np.array([float(sc_b.loc[k, "macro_r"]) for k in b_arms])
    b_acc = np.array([float(sc_b.loc[k, "bal_acc5"]) for k in b_arms])

    # Panels c-f: 4 confusion matrices
    m_fov = _load_cm(cm_a, "arm", "bagfov", LIN6, val_col="row_pct", tcol="truth", pcol="predicted")
    m_disj = _load_cm(cm_a, "arm", "b1disjoint", LIN6, val_col="row_pct", tcol="truth", pcol="predicted")
    m_k16 = _load_cm(cm_b, "arm", "k16", LIN5, val_col="row_pct", tcol="true", pcol="pred")
    m_a5 = _load_cm(cm_b, "arm", "k16_a5", LIN5, val_col="row_pct", tcol="true", pcol="pred")

    pal = pfig.colors(["Marker r", "Lineage accuracy"], baseline=[], primary="Marker r", root=ROOT, persist=False)
    c_r, c_acc = pal[0], pal[1]
    cmap_seq = pfig.cmap("house", kind="seq")

    def build():
        fig, placeholder = pfig.figure(height_mm=148, slide_mm="full")
        placeholder.remove()
        grid = fig.add_gridspec(2, 4, height_ratios=(0.88, 1.05), width_ratios=(1.0, 1.0, 1.0, 1.0))

        ax_a = fig.add_subplot(grid[0, 0:2])
        ax_b = fig.add_subplot(grid[0, 2:4])
        ax_c = fig.add_subplot(grid[1, 0])
        ax_d = fig.add_subplot(grid[1, 1])
        ax_e = fig.add_subplot(grid[1, 2])
        ax_f = fig.add_subplot(grid[1, 3])

        x = np.arange(5)
        w = 0.36
        ax_a.bar(x - w / 2, a_r, width=w, color=c_r, edgecolor="black", linewidth=0.55 * pfig.K, label="Mean 8-marker r (BSCCM)")
        ax_a.bar(x + w / 2, a_rec, width=w, color=c_acc, edgecolor="black", linewidth=0.55 * pfig.K, label="6-lineage recall (BSCCM)")
        ax_a.axhline(0.0, ls=":", lw=0.75, color="#666666")
        ax_a.set(ylabel="BSCCM score", ylim=(-0.15, 0.78), xticks=x)
        ax_a.set_xticklabels(a_lbls)
        ax_a.legend(loc="upper right", frameon=False)
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

        ax_b.bar(x - w / 2, b_r, width=w, color=c_r, edgecolor="black", linewidth=0.55 * pfig.K, label="Mean 9-marker r (S-BIAD452)")
        ax_b.bar(x + w / 2, b_acc, width=w, color=c_acc, edgecolor="black", linewidth=0.55 * pfig.K, label="5-lin. bal. acc. (S-BIAD452)")
        ax_b.axhline(0.20, ls="--", lw=0.75, color="#888888", label="5-lin. chance (0.20)")
        ax_b.set(ylabel="Unseen-donor S-BIAD452 score", ylim=(0.0, 0.98), xticks=x)
        ax_b.set_xticklabels(b_lbls)
        ax_b.legend(loc="upper right", frameon=False)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)

        cm_specs = [
            (ax_c, m_fov, LIN6, f"1:1 Unp. FOV ({100*a_rec[1]:.1f}%)", "True lineage (BSCCM)", False),
            (ax_d, m_disj, LIN6, f"Not 1:1 Const. ({100*a_rec[4]:.1f}%)", "", False),
            (ax_e, m_k16, LIN5, f"Not 1:1 Varied K=16 ({100*b_acc[2]:.1f}%)", "True lineage (S-BIAD452)", False),
            (ax_f, m_a5, LIN5, f"Not 1:1 K=16+5% ({100*b_acc[4]:.1f}%)", "", True),
        ]
        for ax, M, lins, xl, yl, show_cb in cm_specs:
            cb = pfig.heatmap(
                ax, M, lins, lins,
                cmap=cmap_seq, vmin=0.0, vmax=100.0,
                label="Row %" if show_cb else None,
                values="{:.0f}",
            )
            if not show_cb and cb is not None:
                cb.remove()
            ax.set(xlabel=xl, ylabel=yl)
            ax.tick_params(axis="x", labelrotation=28)

        for lt, ax in zip("abcdef", (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_all_pairing_cases_summary"),
        venue="nature",
        fig_no="17",
        source=[str(BSCCM_SC.relative_to(ROOT)), str(BSCCM_CM.relative_to(ROOT)), str(B2_SC.relative_to(ROOT)), str(B2_CM.relative_to(ROOT))],
        title="Unified comparison of paired, 1:1 unpaired FOV, and not-1:1 unpaired supervision regimes across marker recovery and lineage confusion.",
        claim=(
            f"Across every pairing case: 1:1 unpaired matching within natural FOVs keeps 90.2% of paired BSCCM correlation "
            f"({a_r[1]:.3f} vs {a_r[0]:.3f}; 6-lineage recall {100*a_rec[1]:.1f}%) before collapsing at >=64 cells ({a_r[2]:.3f}) "
            f"and constant-mix disjoint pools ({a_r[4]:.3f}, {100*a_rec[4]:.1f}%); on separate S-BIAD452 donor pools, "
            f"varying cell composition across K = 16 aliquots lifts unseen-donor r from {b_r[1]:.3f} (const. mix K = 1, "
            f"{100*b_acc[1]:.1f}% acc.) to {b_r[2]:.3f} ({100*b_acc[2]:.1f}% acc.) and adding 5% paired cells reaches {b_r[4]:.3f} "
            f"({100*b_acc[4]:.1f}% acc., vs paired {b_r[0]:.3f} / {100*b_acc[0]:.1f}%)."
        ),
        method=(
            "Top panels summarize cross-draw BSCCM (8 markers, 6 lineages) and unseen-donor S-BIAD452 LODO (9 markers, "
            "5 lineages) across paired, 1:1 unpaired bag, and not-1:1 disjoint pool regimes. Bottom panels display "
            "row-normalised lineage confusion matrices (%) for key BSCCM and S-BIAD452 regimes."
        ),
        params={
            "BSCCM cases": f"Paired {a_r[0]:.3f}/{100*a_rec[0]:.1f}%, FOV {a_r[1]:.3f}/{100*a_rec[1]:.1f}%, Bag64 {a_r[2]:.3f}, Slide {a_r[3]:.3f}, ConstDisj {a_r[4]:.3f}/{100*a_rec[4]:.1f}%",
            "S-BIAD452 LODO cases": f"Paired {b_r[0]:.3f}/{100*b_acc[0]:.1f}%, K=1 {b_r[1]:.3f}/{100*b_acc[1]:.1f}%, K=16 {b_r[2]:.3f}/{100*b_acc[2]:.1f}%, +1% {b_r[3]:.3f}/{100*b_acc[3]:.1f}%, +5% {b_r[4]:.3f}/{100*b_acc[4]:.1f}%",
        },
        panels={
            "a": {"legend": "BSCCM cross-draw 8-marker correlation and 6-lineage recall from Paired (1:1) through FOV bags (~8 cells), 64-cell bags, whole slides, and constant-mix disjoint halves.", "why": "Shows the 1:1 unpaired FOV sweet spot vs large-bag/constant-mix failure."},
            "b": {"legend": "S-BIAD452 unseen-donor 9-marker correlation and 5-lineage balanced accuracy comparing Paired (1:1), Not 1:1 constant mix (K=1), Varied aliquots (K=16), and K=16 + 1%/5% paired anchors.", "why": "Quantifies rescue of completely separate unpaired pools via composition shifts and sparse anchors."},
            "c": {"legend": "BSCCM 6-lineage confusion matrix for 1:1 unpaired FOV bags (~8 cells).", "why": "Confirms all 6 lineages stay diagonal without cell-level correspondence."},
            "d": {"legend": "BSCCM 6-lineage confusion matrix for Not 1:1 constant-mix disjoint halves.", "why": "Visualizes complete non-identifiability when cell mix does not vary."},
            "e": {"legend": "S-BIAD452 5-lineage confusion matrix for Not 1:1 varied aliquots (K=16, 0% paired).", "why": "Shows all 5 diagonals re-emerging purely from composition shifts."},
            "f": {"legend": "S-BIAD452 5-lineage confusion matrix for Not 1:1 K=16 + 5% paired anchors.", "why": "Demonstrates clean diagonal recovery matching near-paired performance."},
        },
        arrangement="Top row (a-b) summarizes quantitative recovery across every case on both benchmarks; bottom row (c-f) contrasts the corresponding confusion matrices.",
    )
    print("DELIVERED:", OUT / "BSCCM_all_pairing_cases_summary")


if __name__ == "__main__":
    main()
