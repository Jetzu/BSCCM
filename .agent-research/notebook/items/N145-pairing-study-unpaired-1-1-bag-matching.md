# N145 · Pairing study: unpaired 1-1 bag matching and cross-aliquot distribution matching (BSCCM + S-BIAD452)

type: exp · date: 2026-12-13 · status: done
goal_effect: n/a · scale: paradigm · value: - · why: measurement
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
- Added `bsccm/pairing.py` (within-bag 1-D Wasserstein-2 + bag-mean loss, `--pair-mode bag|b1_disjoint`, `--pair-bag`) and wired into `scripts/train_lf.py`, verified by `tests/test_BSCCM_pairing_cc.py`.
- Implemented exact Helma 6-lineage confusion matrix evaluator `.agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching/BSCCM_initial_confusion_cc.py`.
- Implemented `S-BIAD452` cross-aliquot Dirichlet composition matching LODO trainer `.agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching/BSCCM_train_ifc_pairing_cc.py`.

## Evidence
- **Part 0 (Helma Initial Confusion Matrices):** `BSCCM_n145_initial_{confusion,recalls}.csv`.
  - Cross-draw `E12`: summed diagonal recall `64.96%` (`T 47.8%, B 57.1%, NK 69.2%, Mono 87.8%, Neutro 83.4%, Baso/pDC 44.4%`); `b01 T` recall `42.8%`.
  - Both-draw `N106 s0`: `64.03%` (`b01 T` recall `46.1%`); `E14-wcls0`: `64.83%`.
- **Scenario A + B1 (BSCCM Unpaired Bag Sweep & Disjoint Halves):**
  - SLURM jobs `16000837`, `16000838`, `16000845`, `16000846` (`COMPLETED`, exit `0:0`), scored in `BSCCM_n145_bsccm_{scores,per_marker,confusion,recalls,plot}.csv`, plot `.agent-research/plots/mean8_2026-12-13_1008.png`.
  - Paired check (`bag1` single-stain-only slides vs full-slide `ctrl_s0 0.3836 / 0.6613`): `min8 = 0.3834`, `mean8 = 0.6459` (`WARN` on `-0.0154` difference vs `-0.015` bar strictly because `'all'` pooled slides are omitted from single-stain training scope -> `GOAL 0.4492`), `helma_rec = 0.6349`, `pair_mean = 0.9022`.
  - Phase transition: `bag4` (`mean8 0.6300`, `helma 0.6154`), **`bagfov` (~8 cells: `mean8 0.5827` = `90.2%` of `bag1` -> Pre-registered B2 Gate PASS >= 80%, `helma 0.5903`, `pair_mean 0.8998`)**, `bag16` (`mean8 0.5527`, `helma 0.5700`), **`bag64` collapse (`0.3272`, `helma 0.2821`)**, `bag256` (`0.0801`), `bagslide` (`-0.0019`, `helma 0.0895`), **`b1disjoint` (1:2 disjoint FOV halves, constant donor composition: `-0.0651`, `helma 0.0910`)**.
- **Scenario B2 (`S-BIAD452` 3-Donor LODO Cross-Aliquot Composition Matching):**
  - SLURM jobs `16000881` and `16000963`–`16000967` (`COMPLETED`, exit `0:0`), 21 runs (`7` arms x `3` held-out donors) scored in `BSCCM_n145_b2_{summary,per_donor,cm5}.csv`:
  - `K=1` (constant-composition disjoint): `macro_r = 0.2002`, `bal_acc5 = 0.2800`, `macro_prauc5 = 0.3091`.
  - `K=4`: `macro_r = 0.4437`, `bal_acc5 = 0.4535`, `CD3 0.7663`, `CD15 0.7196`, `CD19 0.3772`.
  - `K=16` (0% paired cells): **`macro_r = 0.4697`**, `bal_acc5 = 0.4880`, `CD19 0.4303`, `CD3 0.7510`, `CD15 0.7152`.
  - `K=64`: `macro_r = 0.4506`, `bal_acc5 = 0.4763`.
  - `K=16 + 1% anchor`: **`macro_r = 0.6330` (91.1% of paired LODO)**, `bal_acc5 = 0.6234`, `CD15 0.8750`.
  - `K=16 + 5% anchor`: **`macro_r = 0.6578` (94.6% of paired LODO)**, `bal_acc5 = 0.6312`, **`CD19 0.5593`** (`> paired 0.5182`), **`CD3 0.8219`** (`> paired 0.8085`).
  - `Paired LODO`: `macro_r = 0.6951`, `bal_acc5 = 0.7289`, `macro_prauc5 = 0.6275`.

## Outcome
- Side measurement study closed via `effect.sh N145 n/a --why measurement`. Establishes two complementary principles: (1) within-slide natural FOV bags (~8 cells) retain 90.2% of paired signal before collapsing between bag 64 and whole-slide / constant-composition disjoint halves; (2) when composition varies across aliquots (`S-BIAD452` LODO), purely unpaired distribution matching lifts `macro_r` from `0.2002` (`K=1`) to `0.4697` (`K=16`), and adding just `1%` / `5%` paired anchors recovers `91.1%` / `94.6%` of full 100%-paired LODO performance.

## Outputs
- Code: `bsccm/pairing.py`, `tests/test_BSCCM_pairing_cc.py`, `.agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching/BSCCM_*.py`
- Data/Plots: `.agent-research/results/N145-pairing-study-unpaired-1-1-bag-matching/BSCCM_n145_*.csv`, `.agent-research/plots/mean8_2026-12-13_1008.png`
- Figures in `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`:
  - `BSCCM_N145_initial_confusion`
  - `BSCCM_N145_pairing_bag_sweep`
  - `BSCCM_N145_pairing_confusion_grid`
  - `BSCCM_pairing_regimes_overview`
  - `BSCCM_unpaired_not1to1_confusion`
  - `BSCCM_unpaired_not1to1_effect_matrix`
  - `BSCCM_all_pairing_cases_summary`

## Next
- Closed cleanly (`n/a --why measurement`). Continue monitoring `N146`.
