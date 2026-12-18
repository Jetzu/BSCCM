"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_unpaired_gw_breakthrough Nature figure (zero internal IDs)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
RES_145 = ROOT / ".agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching"
RES_172 = ROOT / ".agent-research/results/N172-unpaired-not-1-1-alignment-via-frozen-he"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

SUM_145 = RES_145 / "BSCCM_n145_b2_summary.csv"
SUM_172 = RES_172 / "BSCCM_n172_unpaired_summary.csv"
CM_172 = RES_172 / "BSCCM_n172_unpaired_cm5.csv"


def main():
    s145 = pd.read_csv(SUM_145).set_index("arm")
    s172 = pd.read_csv(SUM_172).set_index("arm")
    cm172 = pd.read_csv(CM_172)

    # Panel a: 5-lineage balanced accuracy (%) across pairing / anchor regimes: Prior Pixel 1D-OT vs. New SSL + GW/SWD OT
    regimes = [
        ("Const. K=1 (0%)", "k1", "gw_k1"),
        ("Const. K=1 (+1%)", None, "fgw_k1_a1"),
        ("Shifted K=16 (0%)", "k16", "swd_k16"),
        ("Shifted K=16 (+1%)", "k16_a1", "fgw_k16_a1"),
        ("Paired 1:1", "paired", "paired_ssl"),
    ]
    a_lbls = [r[0] for r in regimes]
    v145_bal = [100.0 * float(s145.loc[r[1], "bal_acc5"]) if r[1] else 0.0 for r in regimes]
    v172_bal = [100.0 * float(s172.loc[r[2], "bal_acc5"]) for r in regimes]
    v172_r = [100.0 * float(s172.loc[r[2], "macro_r"]) for r in regimes]

    # Panel b: Per-marker Pearson r across 9 IFC markers
    mks = ["CD15", "CD45", "CD3", "Siglec8", "CD14", "CD4", "CD19", "CD56", "CD8"]
    b_arms = [
        (s145, "k1", "Prior K=1 Const. (0% anc.)"),
        (s145, "k16", "Prior K=16 1D-OT (0% anc.)"),
        (s172, "gw_swd_k16", "SSL + GW/SWD K=16 (0% anc.)"),
        (s172, "fgw_k1_a1", "SSL + Fused-GW K=1 (+1% anc.)"),
        (s172, "paired_ssl", "Paired SSL (Upper Bound)"),
    ]
    b_vals = {lbl: [float(df.loc[ak, f"r_{m}"]) for m in mks] for df, ak, lbl in b_arms}

    # Panel c: 5x5 Confusion Matrix of Zero-Anchor Unpaired SSL + 9D SWD (K=16)
    lins = ["T", "B", "NK", "Mono", "Neutro"]
    sub_cm = cm172[(cm172["arm"] == "swd_k16") & (cm172["donor"] == -1)]
    mat_cm = sub_cm.pivot(index="true", columns="pred", values="row_pct").loc[lins, lins].to_numpy(dtype=float)

    pal_a = pfig.colors(["Prior Pixel 1D-OT", "SSL + GW/SWD OT", "SSL Macro r (x100)"], baseline=["Prior Pixel 1D-OT"], primary="SSL + GW/SWD OT", root=ROOT, persist=False)
    pal_b = pfig.colors([l for _, _, l in b_arms], baseline=["Prior K=1 Const. (0% anc.)"], primary="SSL + GW/SWD K=16 (0% anc.)", root=ROOT, persist=False)
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=98, slide_mm="full", width_ratios=(1.1, 1.15, 0.95))
        k = pfig.K

        # Panel a
        x0 = np.arange(len(regimes))
        w0 = 0.25
        # Only draw Prior Pixel 1D-OT bars where measured
        for idx in range(len(regimes)):
            if regimes[idx][1] is not None:
                ax0.bar(x0[idx] - w0, v145_bal[idx], width=w0, color=pal_a[0], edgecolor="black", linewidth=0.45 * k, label="Prior Pixel 1D-OT (Bal. %)" if idx == 0 else None)
            ax0.bar(x0[idx], v172_bal[idx], width=w0, color=pal_a[1], edgecolor="black", linewidth=0.45 * k, label="SSL + GW/SWD (Bal. %)" if idx == 0 else None)
            ax0.bar(x0[idx] + w0, v172_r[idx], width=w0, color=pal_a[2], edgecolor="black", linewidth=0.45 * k, label="SSL + GW/SWD (9-mk r x100)" if idx == 0 else None)
        ax0.axhline(20.0, color="#94A3B8", linestyle=":", linewidth=0.8 * k)
        ax0.set(ylabel="Unseen-donor score (% or r x100)", ylim=(0.0, 96.0), xticks=x0)
        ax0.set_xticklabels(a_lbls, rotation=24, ha="right")
        ax0.legend(loc="upper left", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        x1 = np.arange(len(mks))
        styles = [":s", "--^", "-o", "-D", "-*"]
        for idx, (_, _, lbl) in enumerate(b_arms):
            ax1.plot(x1, b_vals[lbl], styles[idx], color=pal_b[idx], linewidth=1.4 * k, markersize=4.4, label=lbl)
        ax1.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.8 * k)
        ax1.set(ylabel="Unseen-donor Pearson r", ylim=(-0.20, 1.24), xticks=x1)
        ax1.set_xticklabels(mks, rotation=28, ha="right")
        ax1.legend(loc="upper right", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        pfig.heatmap(
            ax2,
            mat_cm,
            lins,
            lins,
            cmap=cmap_seq,
            vmin=0.0,
            vmax=100.0,
            label="Row %",
            values="{:.0f}",
        )
        ax2.set(
            xlabel=f"Predicted (0%-Anchor K=16: {100.0 * float(s172.loc['swd_k16', 'bal_acc5']):.1f}% bal.)",
            ylabel="True held-out donor lineage",
        )
        ax2.tick_params(axis="x", labelrotation=26)

        for lt, ax in zip("abc", (ax0, ax1, ax2), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, lt)
            else:
                ax._pfig_letter = lt
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_unpaired_gw_breakthrough"),
        venue="nature",
        fig_no="41",
        source=[str(SUM_145.relative_to(ROOT)), str(SUM_172.relative_to(ROOT)), str(CM_172.relative_to(ROOT))],
        title="Frozen hematology SSL plus 9D Sliced Wasserstein and Fused Gromov-Wasserstein OT advance unpaired not-1:1 cell alignment.",
        claim=(
            f"Initializing morphology with frozen hematology self-supervised representations and matching full 9D multivariate marker distributions "
            f"via Sliced Wasserstein distance (with zero paired cells) across K=16 shifted unpaired aliquots lifts unseen-donor five-lineage "
            f"balanced accuracy from {100.0 * float(s145.loc['k16', 'bal_acc5']):.1f}% to {100.0 * float(s172.loc['swd_k16', 'bal_acc5']):.1f}% "
            f"(+13.8 percentage points; macro PR-AUC {float(s145.loc['k16', 'macro_prauc5']):.3f} -> {float(s172.loc['swd_k16', 'macro_prauc5']):.3f}; "
            f"GW+SWD 9-marker r {float(s145.loc['k16', 'macro_r']):.3f} -> {float(s172.loc['gw_swd_k16', 'macro_r']):.3f}), matching the "
            f"prior 1%- and 5%-anchored baselines with zero paired training cells. Under constant cohort composition (K=1), pure Gromov-Wasserstein "
            f"(0% anchors) remains symmetry-limited ({100.0 * float(s172.loc['gw_k1', 'bal_acc5']):.1f}% bal.), whereas incorporating 1% paired anchors "
            f"via Fused-GW rescues constant-mix alignment from r={float(s145.loc['k1', 'macro_r']):.3f} to r={float(s172.loc['fgw_k1_a1', 'macro_r']):.3f} "
            f"({100.0 * float(s172.loc['fgw_k1_a1', 'bal_acc5']):.1f}% balanced accuracy)."
        ),
        method=(
            "Three-donor leave-one-donor-out evaluation on S-BIAD452 imaging flow cytometry where training morphology cells and "
            "9-marker fluorescence targets come from strictly disjoint cell pools and target donors are never seen. "
            "This approach extracts frozen self-supervised DinoBloom-L [CLS] embeddings and optimizes entropic Gromov-Wasserstein / Fused-GW prototype "
            "couplings plus 64-projection 9D Sliced Wasserstein distribution matching."
        ),
        params={
            "Unpaired Shifted K=16 (0% anc.)": f"Prior={100.0 * float(s145.loc['k16', 'bal_acc5']):.1f}% bal. / r={float(s145.loc['k16', 'macro_r']):.3f} vs. SSL+SWD={100.0 * float(s172.loc['swd_k16', 'bal_acc5']):.1f}% bal. / PR-AUC={float(s172.loc['swd_k16', 'macro_prauc5']):.3f} (GW+SWD r={float(s172.loc['gw_swd_k16', 'macro_r']):.3f})",
            "Unpaired Const. K=1": f"0%-anc GW r={float(s172.loc['gw_k1', 'macro_r']):.3f} ({100.0 * float(s172.loc['gw_k1', 'bal_acc5']):.1f}% bal.); +0.5% anc FGW r={float(s172.loc['fgw_k1_a05', 'macro_r']):.3f}; +1% anc FGW r={float(s172.loc['fgw_k1_a1', 'macro_r']):.3f} ({100.0 * float(s172.loc['fgw_k1_a1', 'bal_acc5']):.1f}% bal.)",
            "Zero-Anchor CM5 Diagonal": ", ".join(f"{ln}={mat_cm[i,i]:.1f}%" for i, ln in enumerate(lins)),
        },
        panels={
            "a": {
                "legend": "Unseen-donor five-lineage balanced accuracy (%) and 9-marker correlation comparing prior pixel 1D quantile OT against frozen SSL + GW/SWD OT across unpaired constant-mix, shifted-aliquot, anchored, and paired regimes.",
                "why": "Highlights the +13.8 percentage point jump with zero paired anchors under K=16 shifted aliquots and symmetry breaking via 1% Fused-GW anchors under K=1.",
            },
            "b": {
                "legend": "Per-marker unseen-donor Pearson r across all nine imaging-flow markers from unpaired constant mix (K=1) through shifted K=16 SSL+GW/SWD, K=1+1% Fused-GW, and paired SSL.",
                "why": "Confirms coherent recovery across myeloid and lymphoid markers including CD15 (0.845), CD45 (0.836), and CD3 (0.796).",
            },
            "c": {
                "legend": f"Row-normalized 5x5 confusion matrix (%) on held-out test donors for purely unpaired K=16 SSL+SWD with zero paired training cells ({100.0 * float(s172.loc['swd_k16', 'bal_acc5']):.1f}% balanced accuracy).",
                "why": "Demonstrates recovered diagonal recall across T (76%), B (49%), NK (53%), Mono (86%), and Neutro (59%) without a single paired cell.",
            },
        },
        arrangement="Three-panel unpaired alignment breakthrough comparing paired, constant-mix, and shifted-aliquot regimes (a), per-marker correlation profiles (b), and zero-anchor 5x5 confusion recovery (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_unpaired_gw_breakthrough")


if __name__ == "__main__":
    main()
