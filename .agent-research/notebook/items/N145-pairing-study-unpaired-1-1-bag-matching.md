# N145 · Pairing study: unpaired 1-1 bag matching and cross-aliquot distribution matching (BSCCM + S-BIAD452)

type: exp · date: 2026-12-13 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal

Side study (collaborator request, not a GOAL.md attempt; closes via `effect.sh N145 n/a --why measurement`): determine whether label-free -> surface-marker prediction and 6-lineage WBC classification still work when training images and fluorescence are NOT paired per cell. Also recreate the initial Helma 6-lineage confusion matrix (`E12` cross-draw + `N106` both-draw) on the exact N097/Helma definition.

## Plan

### Pre-registration & Compute Budget
- **Estimated GPU-h (< 25 GPU-h rule):**
  - Baseline `convnext_base` BSCCM `b1to0` = 23.2 min (0.39 GPU-h), `b0to1` = 13.1 min (0.22 GPU-h) per `n134_ctrl_b400_s2/result.json`.
  - Scenario A (7 bag sizes × 2 dirs = 14 single-stain runs): ~3.5–4.3 GPU-h.
  - Scenario B1 (2 disjoint-halves negative-control runs): ~0.35 GPU-h.
  - Scenario B2 (`S-BIAD452` LODO ConvNeXt-B, 0.14 GPU-h/run × 15–21 runs across 3 donors): ~2.1–3.0 GPU-h.
  - **Total budget: ~6.0–7.7 GPU-h** (< 25 GPU-h). All screens use seed 0.

### Part 0: Recreate Initial Helma 6-Lineage Confusion Matrix (CPU)
- Exact Helma definition on held-out split-2 cells:
  - Lineages: `T (CD3), B (CD19), NK (CD56), Mono (CD14), Neutro (CD16), Baso/pDC (CD123)`.
  - Per direction (`b10`, `b01`): z-score the 6 predicted lineage columns across ALL split-2 evaluation cells of that draw; `pred = argmax_6(Z)`.
  - True lineage cells: `single:<marker>` positive cells gated by 2-component `GaussianMixture(2, random_state=0)` density valley on the evaluation draw's single-stain slide, raised to `max(valley, median + 3 * 1.4826 * MAD)` for all markers except `CD16`.
  - Sum raw 6×6 count matrices over `b10` and `b01` and normalise rows to 100%; report per-direction recall and `n` per row for `E12` (cross-draw, 23 runs/dir from `N138 e12_members.csv`) and `N106` (both-draw `n106_ref_fov_s0`, plus `s0+s1` and `E14-wcls0` in CSV).
  - Reference check: cross-draw `E12` mean recall ~64–65% (`T 48, B 57, NK 69, Mono 88, Neutro 83, Baso/pDC 40–44`); both-draw `N106` 64%; draw-1 `T` recall 43–46% in both.

### Scenario A — 1-1 Unpaired Inside Single-Stain Bags (BSCCM)
- Scope: single-stain training slides (`Mk[tr, :8].any(1)`), where all cells in a bag share the same measured single marker and no `cls3`/`cls10` labels exist (prevents any indirect paired-gate shortcut).
- Bag size sweep: `1` (paired control, same code path), `4`, `16`, `fov` (natural FOV grouping), `64`, `256`, `slide` (whole slide); both directions (`b1to0`, `b0to1`), seed 0.
- Model: ConvNeXt-B400 plain recipe (`--arch convnext_base --epochs 10 --bs 256 --lr 5e-4 --targets targets_v5cx_v10.npz --init-ssl .../n110_ssl_cnxb_400_ex{0,1}/encoder_final.pt`, `--w-cls 0.5` for `b1to0`, `0.0` for `b0to1`).
- Loss per bag and marker: `0.5 * bag_mean_MSE + 0.5 * 1D_W2_MSE`, where `1D_W2_MSE` matches sorted bag predictions against sorted bag labels (exact 1-D Wasserstein-2), or against midpoint label quantiles precomputed per bag when bag size > batch size (`slide`). Reduces identically to masked MSE at `bag=1`.
- **Pre-registered paired check:** `bag=1` must reproduce `ctrl_b400` (`ctrl_s0` `min8 0.3836`, `mean8 0.6613`; `ctrl_3s` `min8 0.4096 +/- 0.0175`) within `2 * 0.0175` on `min8` and `0.015` on `mean8`.
- **Pre-registered decision rule:** Scenario B2 on `S-BIAD452` runs ONLY IF natural `fov` bags retain `>= 80%` of `bag=1` `mean8`.

### Scenario B1 — Different-Cells Unpaired Negative Control (BSCCM)
- Within each single-stain training slide, partition training FOVs (`split == 0`) 50/50 into disjoint halves: Half 1 provides 50% of its cells as unlabelled images (~25% of slide), Half 2 provides 100% of its cells' labels (~50% of slide) -> zero cell overlap, zero FOV overlap, unequal 1:2 counts.
- Train with per-slide distribution matching (`0.5 * mean_MSE + 0.5 * quantile_1D_W2_MSE`) for `b1to0` and `b0to1`, seed 0.
- Expected outcome: failure to recover marker prediction (non-identifiability under constant single-donor blood composition per draw; documents failure mechanism alongside K026).

### Scenario B2 — Different-Cells Unpaired Cross-Aliquot Matching With Composition Variation (`S-BIAD452` LODO)
- Leave-one-donor-out across all 3 donors (`sample0, sample1, sample2`), `ConvNeXt-B` (`drop_path=0.3, ema=0.995, 15 epochs, bs=256, lr=3e-4`).
- Strictly within training donors (zero test-donor image or label access): partition each training donor 50/50 into disjoint subsets A (images only) and B (labels only), fitting cofactors (`c_tr`) and z-stats (`mu_tr, sd_tr`) strictly on Subset B + anchors (never Subset A or test donor). Gate training-donor lineages strictly on training donors (`n087_sandbox_eval.gate(I_raw)`) as an explicit simulator-oracle aliquot composer to sample composition-matched bags from disjoint pools A and B.
- Sweep `K in {1, 4, 16, 64}` pseudo-samples per training donor built by Dirichlet-reweighted (`alpha=0.5`) resampling of lineages independently from subset A (images) and subset B (labels, unequal 1:2 size ratio), plus `paired` LODO control and `K=16 + 1% / 5%` paired-cell anchor arms.
- Evaluate held-out donor per-marker `r`, `macro_r`, and 6-lineage confusion matrix (`T, B, NK, Mono, Neutro, Other`) on `n087_sandbox_eval.gate`.

### Outputs & Figures
- Code: `bsccm/pairing.py`, `--pair-mode`/`--pair-bag` in `scripts/train_lf.py`, `.agent-research/results/N145-*/BSCCM_{initial_confusion,train_ifc_pairing,score_n145_bsccm,score_n145_b2,make_n145_figs}_cc.py`, `tests/test_BSCCM_pairing_cc.py`.
- Figures (`pfig.deliver`, `venue="nature"`, `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`):
  1. `BSCCM_N145_initial_confusion` (Part 0: E12 cross-draw + N106 both-draw confusion matrices + per-direction recall)
  2. `BSCCM_N145_pairing_bag_sweep` (Scenario A `mean8`/`min8` vs bag size + `b10`/`b01` points + B1 control)
  3. `BSCCM_N145_pairing_confusion_grid` (Grid of 6-lineage confusion matrices: Paired, FOV, 256, Whole slide, B1 + B2 per K)
  4. `BSCCM_N145_sbiad452_composition` (Scenario B2 per-marker `r` and mean lineage recall vs `K` + anchors)

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N145 n/a --why measurement -->

## Outputs
<!-- files in .agent-research/results/N145-slug/ + external absolute paths -->

## Next
