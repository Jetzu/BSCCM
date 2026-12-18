"""Origin: cc (Claude Code, 2026-12-18) - Deliver BSCCM_training_process_curves Nature figure (zero internal IDs)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)
W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")


def _mean_log_series(run_names: list[str], key_path: tuple[str, ...], max_ep: int) -> np.ndarray:
    mats = []
    for r in run_names:
        d = json.load(open(f"{W}/runs/{r}/result.json"))
        by_ep = {int(row["epoch"]): row for row in d["log"]}
        vals = []
        for ep in range(1, max_ep + 1):
            cur = by_ep[ep]
            for k in key_path:
                cur = cur[k]
            vals.append(float(cur))
        mats.append(vals)
    return np.mean(mats, axis=0)


def main():
    ep6 = np.arange(1, 7)
    ep5 = np.arange(1, 6)

    s1_cnn = ["n159_s1_cnxb_s0_b01", "n159_s1_cnxb_s1_b01"]
    s1_vit = ["n170_s1_sbl_tok_s0_b01", "n170_s1_sbl_tok_s1_b01"]
    s2_fov = [f"n168_s2_cnxb_s{s}_{d}" for s in (0, 1) for d in ("b10", "b01")]
    s2_dst = [f"n169_s2_cnxb_s{s}_{d}" for s in (0, 1) for d in ("b10", "b01")]

    # Panel a: Stage 1 losses (epochs 1-6)
    a_series = {
        "CNN Total Loss": _mean_log_series(s1_cnn, ("train_loss",), 6),
        "ViT-L (CLS) Total Loss": _mean_log_series(s1_vit, ("train_loss",), 6),
        "CNN Cleanet Loss": _mean_log_series(s1_cnn, ("cleanet_train_loss",), 6),
        "ViT-L (CLS) Cleanet Loss": _mean_log_series(s1_vit, ("cleanet_train_loss",), 6),
        "CNN S-BIAD452 Loss": _mean_log_series(s1_cnn, ("ifc_train_loss",), 6),
        "ViT-L (CLS) S-BIAD452 Loss": _mean_log_series(s1_vit, ("ifc_train_loss",), 6),
    }

    # Panel b: Stage 1 validation marker correlation (epochs 1-6)
    b_series = {
        "ViT-L (CLS) S-BIAD452 r": _mean_log_series(s1_vit, ("ifc", "r_mean"), 6),
        "CNN S-BIAD452 r": _mean_log_series(s1_cnn, ("ifc", "r_mean"), 6),
        "ViT-L (CLS) BSCCM 11-mk r": _mean_log_series(s1_vit, ("r_mean_markers",), 6),
        "CNN BSCCM 11-mk r": _mean_log_series(s1_cnn, ("r_mean_markers",), 6),
    }

    # Panel c: Stage 2 polish convergence (epochs 1-5, 2 seeds x 2 draws)
    c_series = {
        "FOV-Coupled BSCCM r": _mean_log_series(s2_fov, ("r_mean_markers",), 5),
        "ViT-Distilled BSCCM r": _mean_log_series(s2_dst, ("r_mean_markers",), 5),
        "ViT-Distilled Train Loss": _mean_log_series(s2_dst, ("train_loss",), 5),
        "FOV-Coupled Train Loss": _mean_log_series(s2_fov, ("train_loss",), 5),
        "ViT-Distilled HLA-DR r": _mean_log_series(s2_dst, ("r/single:HLA-DR",), 5),
        "FOV-Coupled CD19 r": _mean_log_series(s2_fov, ("r/single:CD19",), 5),
    }

    pal_a = pfig.colors(
        ["Total Loss (CNN)", "Total Loss (ViT)", "Cleanet", "Cleanet ViT", "S-BIAD452", "S-BIAD452 ViT"],
        baseline=["Total Loss (CNN)"],
        primary="S-BIAD452 ViT",
        root=ROOT,
        persist=False,
    )
    pal_b = pfig.colors(list(b_series.keys()), baseline=["CNN BSCCM 11-mk r"], primary="ViT-L (CLS) S-BIAD452 r", root=ROOT, persist=False)
    pal_c = pfig.colors(list(c_series.keys()), baseline=["FOV-Coupled Train Loss"], primary="FOV-Coupled BSCCM r", root=ROOT, persist=False)

    def build():
        fig, (ax0, ax1, ax2) = pfig.figure(1, 3, height_mm=96, slide_mm="full")
        k = pfig.K

        # Panel a
        cols_a = [pal_a[0], pal_a[1], pal_a[2], pal_a[3], pal_a[4], pal_a[5]]
        styles_a = ["--o", "-o", "--s", "-s", "--^", "-^"]
        for idx, (lbl, vals) in enumerate(a_series.items()):
            ax0.plot(ep6, vals, styles_a[idx], color=cols_a[idx], linewidth=1.35 * k, markersize=4.0, label=lbl)
        ax0.set(xlabel="Stage 1 epoch", ylabel="Multi-corpus training loss", ylim=(0.15, 2.85), xticks=ep6)
        ax0.legend(loc="upper right", frameon=False, ncol=1)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel b
        styles_b = ["-o", "--o", "-s", "--s"]
        for idx, (lbl, vals) in enumerate(b_series.items()):
            ax1.plot(ep6, vals, styles_b[idx], color=pal_b[idx], linewidth=1.45 * k, markersize=4.2, label=lbl)
        ax1.set(xlabel="Stage 1 epoch", ylabel="Held-out Pearson r", ylim=(0.55, 0.86), xticks=ep6)
        ax1.legend(loc="upper left", frameon=False, ncol=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel c
        styles_c = ["-o", "--o", "--^", "-^", ":s", ":D"]
        for idx, (lbl, vals) in enumerate(c_series.items()):
            ax2.plot(ep5, vals, styles_c[idx], color=pal_c[idx], linewidth=1.35 * k, markersize=4.0, label=lbl)
        ax2.set(xlabel="Stage 2 epoch", ylabel="Loss or held-out Pearson r", ylim=(0.35, 0.88), xticks=ep5)
        ax2.legend(loc="upper left", frameon=False, ncol=2)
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
        stem=str(OUT / "BSCCM_training_process_curves"),
        venue="nature",
        fig_no="39",
        source=["runs/*/result.json (logged Stage 1 and Stage 2 training trajectories)"],
        title="Epoch-by-epoch optimization dynamics across Stage 1 multi-corpus pre-alignment and Stage 2 BSCCM FOV-denoising polish.",
        claim=(
            f"Across Stage 1 multi-corpus training (epochs 1-6), both ConvNeXt-Base and DINOv3 ViT-Large (CLS-token) backbones converge smoothly "
            f"on BSCCM, S-BIAD452, and Cleanet losses, with ViT-Large CLS pooling lifting unseen-donor S-BIAD452 alignment from "
            f"{b_series['ViT-L (CLS) S-BIAD452 r'][0]:.3f} (epoch 1) to {b_series['ViT-L (CLS) S-BIAD452 r'][-1]:.3f} (epoch 6, vs "
            f"{b_series['CNN S-BIAD452 r'][-1]:.3f} for ConvNeXt-Base). During Stage 2 source-draw polish (epochs 1-5), coupled FOV masking and "
            f"random effects steadily reduce training objective loss ({c_series['FOV-Coupled Train Loss'][0]:.3f} -> "
            f"{c_series['FOV-Coupled Train Loss'][-1]:.3f}) while sustaining cross-draw marker alignment ({c_series['FOV-Coupled BSCCM r'][-1]:.3f}) "
            f"and HLA-DR prediction ({c_series['ViT-Distilled HLA-DR r'][-1]:.3f})."
        ),
        method=(
            "Training losses and held-out validation marker Pearson correlations recorded at the end of each training epoch without test-draw leakage. "
            "Panels a and b average two random seeds per backbone on BSCCM Blood Draw 1-to-2 transfer; panel c averages all four runs (two seeds "
            "across both blood-draw transfer directions) for Stage 2 source-draw polishing."
        ),
        params={
            "Stage 1 Epoch 6 S-BIAD452 r": f"ViT-Large CLS={b_series['ViT-L (CLS) S-BIAD452 r'][-1]:.4f}, ConvNeXt-B={b_series['CNN S-BIAD452 r'][-1]:.4f}",
            "Stage 1 Epoch 6 BSCCM 11-mk r": f"ViT-Large CLS={b_series['ViT-L (CLS) BSCCM 11-mk r'][-1]:.4f}, ConvNeXt-B={b_series['CNN BSCCM 11-mk r'][-1]:.4f}",
            "Stage 2 Epoch 5 Polish": f"FOV-Coupled r={c_series['FOV-Coupled BSCCM r'][-1]:.4f} (loss {c_series['FOV-Coupled Train Loss'][-1]:.4f}), ViT-Distilled r={c_series['ViT-Distilled BSCCM r'][-1]:.4f}",
        },
        panels={
            "a": {
                "legend": "Stage 1 total multi-corpus loss, Cleanet loss, and S-BIAD452 loss over epochs 1-6 for ConvNeXt-Base and DINOv3 ViT-Large (CLS).",
                "why": "Demonstrates balanced joint convergence across heterogeneous label-free datasets.",
            },
            "b": {
                "legend": "Held-out unseen-donor S-BIAD452 9-marker r and held-out BSCCM 11-target mean r over Stage 1 epochs 1-6.",
                "why": "Shows strong cross-instrument transfer gained from CLS-token pooling on ViT-Large relative to ConvNeXt-Base.",
            },
            "c": {
                "legend": "Stage 2 training loss reduction alongside held-out BSCCM marker, HLA-DR, and CD19 correlation over epochs 1-5.",
                "why": "Confirms stable Stage 2 fine-tuning under coupled FOV masking, FOV random effects, and ViT logit distillation without overfitting.",
            },
        },
        arrangement="Three-panel training dynamics progression tracking Stage 1 multi-corpus losses (a), Stage 1 held-out validation correlations (b), and Stage 2 source-draw polish trajectories (c).",
    )
    print("DELIVERED:", OUT / "BSCCM_training_process_curves")


if __name__ == "__main__":
    main()
