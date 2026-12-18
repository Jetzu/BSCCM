"""Origin: cc (Claude Code, 2026-12-18) - Render publication-grade 2-stage training workflow schematic (zero internal IDs)."""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_current_training_process")
OUT.mkdir(parents=True, exist_ok=True)


def _card(ax, x, y, w, h, title, body, fc, ec, title_c="#0F172A", body_c="#334155", lw=1.2, fs_t=8.6, fs_b=7.2, pad=0.15):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.28",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.5 * w,
        y + h - 0.55,
        title,
        ha="center",
        va="top",
        fontsize=fs_t,
        fontweight="bold",
        color=title_c,
        zorder=3,
    )
    ax.text(
        x + 0.5 * w,
        y + h - 1.35,
        body,
        ha="center",
        va="top",
        fontsize=fs_b,
        color=body_c,
        linespacing=1.36,
        zorder=3,
    )


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            linewidth=lw,
            color=color,
            zorder=4,
        )
    )


def _render(path_png: Path, path_svg: Path, fig_w_in: float, fig_h_in: float, dpi: int, k: float):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 24.0)
    ax.set_ylim(0.0, 14.0)
    ax.axis("off")

    # Stage 1 outer zone
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.5),
            7.4,
            12.8,
            boxstyle="round,pad=0.18,rounding_size=0.35",
            facecolor="#F8FAFC",
            edgecolor="#94A3B8",
            linewidth=1.1 * k,
            zorder=1,
        )
    )
    ax.text(4.1, 12.95, "Stage 1: Multi-Corpus Alignment", ha="center", va="top", fontsize=9.0 * k, fontweight="bold", color="#1E293B")

    _card(
        ax,
        0.75,
        8.6,
        6.7,
        3.5,
        "1. Five Open Label-Free Corpora",
        "- BSCCM LED source blood draw only\n- S-BIAD452 IFC (221k, 2 train donors)\n- Healthy Cleanet (13.8k, spectral IFC)\n- LymphoMNIST (64k T/B) & BBBC045",
        "#FFFFFF",
        "#64748B",
        fs_t=8.3 * k,
        fs_b=7.1 * k,
        lw=1.0 * k,
    )
    _card(
        ax,
        0.75,
        4.85,
        6.7,
        2.95,
        "2. Platform Normalization & Backbones",
        "- Per-corpus Dataset FiLM conditioning\n- Dual-family encoders trained jointly:\n  ConvNeXt-Base/L  |  DINOv3 ViT-L / DinoBloom",
        "#EFF6FF",
        "#3B82F6",
        title_c="#1E3A8A",
        fs_t=8.3 * k,
        fs_b=7.1 * k,
        lw=1.1 * k,
    )
    _card(
        ax,
        0.75,
        1.05,
        6.7,
        3.0,
        "3. Joint Alignment + Cosine Warmup",
        "- Shared ~1,024-d cellular latent space\n- Multi-corpus marker MSE + logit-adj. CE\n- Cosine-annealed external loss (1.0 -> 0.2)",
        "#FFFFFF",
        "#64748B",
        fs_t=8.3 * k,
        fs_b=7.1 * k,
        lw=1.0 * k,
    )
    _arrow(ax, 4.1, 8.45, 4.1, 7.95, color="#475569", lw=1.4 * k)
    _arrow(ax, 4.1, 4.70, 4.1, 4.20, color="#475569", lw=1.4 * k)

    # Stage 2 outer zone
    ax.add_patch(
        FancyBboxPatch(
            (8.5, 0.5),
            9.2,
            12.8,
            boxstyle="round,pad=0.18,rounding_size=0.35",
            facecolor="#EFF6FF",
            edgecolor="#2563EB",
            linewidth=1.4 * k,
            zorder=1,
        )
    )
    ax.text(13.1, 12.95, "Stage 2: FOV Denoising & Polish", ha="center", va="top", fontsize=9.0 * k, fontweight="bold", color="#1D4ED8")

    _card(
        ax,
        8.9,
        9.05,
        8.4,
        3.05,
        "4. BSCCM Source Draw + Equivariant Augs",
        "- Warm-start Stage 1 trunk (source draw only)\n- LED dropout, dihedral TTA, FFT phase-mix\n- Slide-level CORAL feature alignment",
        "#FFFFFF",
        "#3B82F6",
        title_c="#1E3A8A",
        fs_t=8.3 * k,
        fs_b=7.1 * k,
        lw=1.1 * k,
    )
    _card(
        ax,
        8.9,
        1.05,
        8.4,
        7.15,
        "5. Coupled FOV-Denoising & Lineage Objectives",
        "A. Consensus FOV Masking\n    Exclude spiked-FOV artifacts from BOTH\n    marker regression and lineage heads\n\n"
        "B. Train-Only Per-FOV Random Effects\n    Zero-decay CD19/CD56 baseline offsets absorb\n    FOV staining drift out of the cell latent\n\n"
        "C. Lymphocyte Margin + Cross-Fam. Distil.\n    Logit-adjusted cosine + hard-neg. SupCon,\n    ViT->CNN logit distil. & Cleanet HLA-DR prior",
        "#FFFFFF",
        "#1D4ED8",
        title_c="#1E3A8A",
        fs_t=8.3 * k,
        fs_b=6.95 * k,
        lw=1.25 * k,
    )
    _arrow(ax, 13.1, 8.90, 13.1, 8.35, color="#1D4ED8", lw=1.4 * k)

    # Arrow Stage 1 -> Stage 2
    _arrow(ax, 7.95, 10.55, 8.40, 10.55, color="#1D4ED8", lw=1.9 * k)

    # Stage 3 outer zone (Inductive Evaluation)
    ax.add_patch(
        FancyBboxPatch(
            (18.4, 0.5),
            5.2,
            12.8,
            boxstyle="round,pad=0.18,rounding_size=0.35",
            facecolor="#F0FDF4",
            edgecolor="#15803D",
            linewidth=1.3 * k,
            zorder=1,
        )
    )
    ax.text(21.0, 12.95, "Inductive Eval", ha="center", va="top", fontsize=9.0 * k, fontweight="bold", color="#166534")

    _card(
        ax,
        18.75,
        8.55,
        4.5,
        3.55,
        "6. Unseen Blood Draw",
        "- Zero target-draw labels,\n  images, stats, or offsets\n- Discard train FOV biases\n- Apply external HLA-DR\n  co-expression prior",
        "#FFFFFF",
        "#16A34A",
        title_c="#166534",
        fs_t=8.2 * k,
        fs_b=7.0 * k,
        lw=1.1 * k,
    )
    _card(
        ax,
        18.75,
        4.65,
        4.5,
        3.10,
        "7. Cross-Family Fusion",
        "- Pool ConvNeXt-B/L +\n  SuperBloom-L + DinoBloom-L\n- Single shared latent\n  predicts markers + classes",
        "#FFFFFF",
        "#16A34A",
        title_c="#166534",
        fs_t=8.2 * k,
        fs_b=7.0 * k,
        lw=1.1 * k,
    )
    _card(
        ax,
        18.75,
        1.05,
        4.5,
        2.85,
        "8. Decoded Readouts",
        "- 8 Surface Markers (r)\n- 6 WBC Lineages (Clean &\n  Global FOV gates)",
        "#DCFCE7",
        "#15803D",
        title_c="#14532D",
        fs_t=8.2 * k,
        fs_b=7.05 * k,
        lw=1.25 * k,
    )
    _arrow(ax, 21.0, 8.40, 21.0, 7.90, color="#15803D", lw=1.4 * k)
    _arrow(ax, 21.0, 4.50, 21.0, 4.05, color="#15803D", lw=1.4 * k)

    # Arrow Stage 2 -> Stage 3
    _arrow(ax, 17.85, 6.40, 18.30, 6.40, color="#15803D", lw=1.9 * k)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path_png, dpi=dpi)
    fig.savefig(path_svg)
    plt.close(fig)


def main():
    _render(OUT / "BSCCM_current_training_process_paper.png", OUT / "BSCCM_current_training_process_paper.svg", 180 / 25.4, 108 / 25.4, 300, 0.72)
    _render(OUT / "BSCCM_current_training_process_slide.png", OUT / "BSCCM_current_training_process_slide.svg", 13.33, 7.5, 220, 1.36)
    (OUT / "BSCCM_current_training_process.md").write_text(
        "# Current Two-Stage Cross-Family Training Workflow\n\n"
        "1. **Stage 1 (Multi-Corpus Pre-Alignment, 6 epochs):** Jointly trains ConvNeXt-Base/Large and DINOv3 ViT-Large encoders across five open label-free WBC corpora (source blood draw BSCCM, S-BIAD452, healthy Cleanet A8, LymphoMNIST, and BBBC045) using dataset-specific FiLM conditioning, shared latent marker MSE, logit-adjusted six-lineage cross-entropy, and cosine-annealed external loss weighting.\n"
        "2. **Stage 2 (Source-Draw FOV Denoising & Polish, 5 epochs):** Fine-tunes on the BSCCM source draw with equivariant LED dropout, dihedral TTA, FFT phase mixing, and slide CORAL, coupling both regression and lineage heads via consensus FOV spike masking, training-only CD19/CD56 per-FOV random effects (wd=0), hard-negative cosine lymphocyte margin losses, cross-family ViT-to-CNN logit distillation, and the external Cleanet HLA-DR prior.\n"
        "3. **Strictly Inductive Evaluation:** Discards training-only FOV offsets and decodes all eight markers and six WBC lineages from held-out blood draws without target-draw leakage.\n"
    )
    print("DELIVERED:", OUT)


if __name__ == "__main__":
    main()
