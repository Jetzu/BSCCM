"""Origin: cc (Claude Code, 2026-12-13) - Publication figure for N143 strict source-OOF Plain-5 distillation.
Purpose: Deliver BSCCM_N143_oof_distillation to /p/home/jusers/gerstung1/jureca/BSCCM_figures/ with:
  - Panel a: 3-seed single-model min8 (CD19) & mean8 across N137-A, N142-A, N143 OOF student, and Plain-5 + N143 + N144.
  - Panel b: 6-lineage classification metrics (bal_raw, macro PR-AUC, pair_b01) comparing N137-A, N142-A, N143 [lin].
  - Panel c: Per-marker Pearson r change of 3-seed N143 student minus N137-A baseline.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES = ROOT / ".agent-research/results/N143-strict-source-oof-plain-5-dense-distilla"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
SC_CSV = RES / "BSCCM_n143_scores.csv"


def main():
    sc = pd.read_csv(SC_CSV).set_index("arm")

    arm_specs = [
        ("N137-A", [f"n137a_s{s}" for s in range(3)]),
        ("N142-A lin", [f"n142a_s{s} [lin]" for s in range(3)]),
        ("N143 OOF stud", [f"n143_s{s} [lin]" for s in range(3)]),
    ]
    names = [a for a, _ in arm_specs]
    g_min8 = [sc.loc[k, "min8"].to_numpy(dtype=float) for _, k in arm_specs]
    g_mean8 = [sc.loc[k, "mean8"].to_numpy(dtype=float) for _, k in arm_specs]
    g_bal = [sc.loc[k, "bal_raw"].to_numpy(dtype=float) for _, k in arm_specs]
    cols = pfig.colors(names, baseline=["N137-A"], primary="N143 OOF stud", root=ROOT, persist=False)

    markers = ["CD16", "CD14", "CD3", "CD45", "CD56", "HLADR", "CD19", "CD123"]
    disp = ["CD16", "CD14", "CD3", "CD45", "CD56", "HLA-DR", "CD19", "CD123"]
    deltas = []
    for mk in markers:
        v143 = sc.loc[[f"n143_s{s} [lin]" for s in range(3)], mk].mean()
        v137 = sc.loc[[f"n137a_s{s}" for s in range(3)], mk].mean()
        deltas.append(float(v143 - v137))
    cmap_div = pfig.cmap("house", kind="diverging").reversed()

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=84, slide_mm="full", width_ratios=(1.0, 1.0, 1.15))

        pfig.bar(ax0, g_min8, cols, names=names, err="sd")
        ax0.axhline(0.415, ls="--", lw=0.9, color="#666666")
        ax0.set(ylabel="Single-model min8 (CD19 r)", ylim=(0.35, 0.45))
        ax0.tick_params(axis="x", labelrotation=15)
        pfig.stats_vs_ref(ax0, "N137-A", paired=True)

        pfig.bar(ax1, g_bal, cols, names=names, err="sd")
        ax1.set(ylabel="6-lineage raw bal. acc.", ylim=(0.60, 0.70))
        ax1.tick_params(axis="x", labelrotation=15)
        pfig.stats_vs_ref(ax1, "N137-A", paired=True)

        y = np.arange(len(disp))
        bcols = [cmap_div(0.82) if d >= 0 else cmap_div(0.18) for d in deltas]
        ax2.barh(y, deltas, color=bcols, edgecolor="black", linewidth=0.6, height=0.62)
        ax2.axvline(0.0, color="black", linewidth=0.8)
        ax2.set_yticks(y)
        ax2.set_yticklabels(disp)
        ax2.invert_yaxis()
        ax2.set(xlabel="Delta r vs N137-A (3-seed mean)", xlim=(-0.055, 0.025))
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_N143_oof_distillation"),
        venue="nature",
        fig_no="7",
        source=[str(SC_CSV.relative_to(ROOT))],
        title="Strict source-OOF Plain-5 distillation into one encoder remains below N137-A on sparse single-marker supervision.",
        claim=(
            "Distilling strict 3-fold source-OOF Plain-5 consensus predictions into a single regularized ConvNeXt-B400 student "
            "with N142-A lineage supervision achieves 3-seed mean min8 = 0.4016, mean8 = 0.6592, and raw balanced accuracy "
            "= 0.6548 versus 0.4072 / 0.6636 for N137-A (failing >0.671 mean8), while Plain-5 + N143 + N144 lifts ensemble "
            "macro PR-AUC to 0.6905."
        ),
        method=(
            "Twelve out-of-fold Plain-5 teachers (ConvNeXt-B400, ConvNeXt-L200, ResNet50 SSL across split 0, 1, 2 holdouts "
            "within each training draw) exported dense 13-target EMA consensus maps. Regularized ConvNeXt-B400 students "
            "(n = 3 matched seeds) trained with weight 0.5 pseudo-label loss plus N142-A logit-adjusted lineage loss and were "
            "evaluated on held-out Draw-0/Draw-1 split-2 cells."
        ),
        params={
            "seeds per arm": 3,
            "OOF teachers": "12 runs (ConvNeXt-B400, ConvNeXt-L200, ResNet50 SSL across splits 0/1/2)",
            "student single 3s": "min8=0.4016, mean8=0.6592, bal_raw=0.6548",
            "Plain-5 + N143 + N144": "min8=0.4257, mean8=0.6801, GOAL=0.7078, macro_prauc=0.6905",
        },
        panels={
            "a": {
                "legend": (
                    "Single-model min8 Pearson r (CD19) across n = 3 matched seeds per arm (mean +/- s.d., open circles "
                    "individual seeds). Dashed line marks the pre-registered 0.415 kill bar. Paired t-tests vs N137-A "
                    "with Holm adjustment."
                ),
                "why": "Tests whether strict out-of-fold Plain-5 dense consensus removes FOV memorisation and lifts CD19.",
            },
            "b": {
                "legend": (
                    "Uncensored inductive 6-lineage raw balanced accuracy across n = 3 matched seeds (mean +/- s.d.). "
                    "Paired t-tests vs N137-A with Holm adjustment."
                ),
                "why": "Compares downstream 6-lineage classification against N142-A without and with OOF distillation.",
            },
            "c": {
                "legend": "Per-marker 3-seed mean Pearson r difference between N143 student [lin] and N137-A baseline.",
                "why": "Identifies CD123 (-0.0451) as the primary regression under single-draw consensus pseudo-labels.",
            },
        },
        arrangement=(
            "Panels a and b compare single-model CD19 min8 and 6-lineage raw balanced accuracy against N137-A and N142-A, "
            "and panel c resolves the per-marker shift across all eight surface targets."
        ),
    )
    print("DELIVERED N143 DISTIL FIGURE TO:", OUT / "BSCCM_N143_oof_distillation")


if __name__ == "__main__":
    main()
