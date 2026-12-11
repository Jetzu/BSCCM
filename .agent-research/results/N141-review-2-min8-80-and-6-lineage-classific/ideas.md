# N141 Synthesized Ideas & Portfolio (2026-12-11)

Synthesized from `agents/lit_search.md`, `agents/assumption_breaker.md`, `agents/outsider.md`, `agents/redteam.md`, and first-hand reproduction (`task-917`):
- **First-hand reproduction (`task-917`):**
  1. `b01` gate prevalences sum to `1.0378` (`> 1.0`, violating mutual exclusivity) while `b10` sums to `0.9112` (`~8.9%` unlabeled eosinophils/double-negatives).
  2. `b01 CD3` is `46.7%` left-clamped at `-0.463`, pulling GMM valley down to `-0.143` vs `>0.30` true T cutoff; fixing `b01 CD3 > 0.30` lifts `n137a_ens3 [reg]` `bal6_b01` to `0.6396` vs `n140a_ens3 [lin]` `0.6392`.
  3. Oracle additive-bias ceiling (`argmax_c (S_c + b_c)`) gives `n140a_ens3 [lin] = 0.6855` vs `n137a_ens3 [reg] = 0.6816` (`+0.0039` only), refuting the hypothesis that pure prior calibration on current 1-of-6 focal logits reaches `0.74–0.80` without fixing label/gating assumptions, rare-positive overfitting (`b01 T_vs_B -0.102`), and representation/spatial cues.

## Ranked Candidates (`P(success) * gain / cost`)

1. **[PORTFOLIO -> N142, `paradigm`] Uncensored Inductive Lineage Classification: Decoupled Multi-Label Logit-Adjusted vs. 7-Class (`+Other/Eos`) Surrogate Complementary Softmax + Inductive Multi-Instrument Benchmark** (Cost ~3.0 GPU-h; High gain on 6-lineage classification + clean `min8 >= 0.407`).
   - *Design:* Fix `gmm_valley_threshold` left-censoring clamp (`y > y.min() + eps` when clamped `>15%`) and remove test-batch `Z`-scoring leak in `BSCCM_score_n140_cc.py` (use source-draw calibration). Keep `--lin-reg-auc-mult 0.0` (decoupled `reg` so sparse `CD19` stays clean, `>= 0.407`), add marker-stratified positive batch floor / gentle `auc` on `lin` only, and compare head-to-head across 3 seeds × 2 dirs on `N137-A ConvNeXt-B400`:
     - **Arm A (`mlabel`):** Multi-label calibrated focal BCE (`alpha`-balanced) + Menon source-prior logit bias (handles true `CD56+CD3+` NKT, `CD16+` NK, `CD123+` pDC/Baso/Mono, and `Eos` all-zero!).
     - **Arm B (`compl7`):** 7-class (`T, B, NK, Mono, Neutro, Baso/pDC, Other/Eos`) non-negative Surrogate Complementary Softmax (Chou et al. ICML 2020) + Menon prior adjustment (`q_c / pi_c^alpha`).
   - *Score on:* uncensored BSCCM multi-label PR-AUC/AUROC & fixed-gate `bal_acc6` + `slide_ctrl` AND external cross-donor `S-BIAD452` 8-subtype balanced accuracy / `Cleanet` multi-marker `r`.

2. **[PORTFOLIO -> N143, `paradigm`] Strict Source-OOF `Plain-5` Multi-Teacher Distillation (No `tpfov`/`cytoland`) + `S-BIAD452` LODO Donor-Regularization Falsifier** (Cost ~3.5 GPU-h; Tests whether 1-of-8 sparsity limits single-encoder `mean8` AND whether `N137-A` closes `S-BIAD452` cross-donor `0.92 -> 0.54`).
   - *Design (incorporating `redteam` critique):* Never distill in-sample `E14-wcls0`. Generate strictly out-of-fold `--holdout-split` predictions from clean plain teachers (`ConvNeXt-B400`, `ConvNeXt-L`, `ResNet50`) with AGRE-KD variance-aware weighting, distill dense 13-target consensus + calibrated lineage logits into ONE `N137-A` / `N129` regularized student (`3 seeds` single-model mean vs `n137a_s0` `mean8 0.6708, GOAL 0.6989`), AND directly test `N137-A` regularization (`DropPath 0.3, rad=2, CORAL`) on `S-BIAD452` 3-donor LODO (`r_other_donor`: current `0.451–0.540`, `BalAcc ~0.70`).

3. **[PORTFOLIO -> N144, `module`] High-Resolution Core/Annulus Dual-Zoom (`--dual-zoom 2`) + Non-Linear Prototype/MoE Decoder on Shared `h` + SCIP Morphology Auxiliary** (Cost ~0.1 GPU-h frozen probe + ~2.5 GPU-h E2E; Attacks sub-micron B/T/NK chromatin & Baso/Eos granule separation inside `h`).
   - *Evidence:* `N140 lin` outperformed `reg` from the SAME `h` (`NK .764`, `Baso .525`), showing linear `nn.Linear(NF, 13)` underuses nonlinear structure in `h`, while `stride-4` 128x128 GAP blurs fine nuclear/granule structure and includes neighboring cells. Start with a `<0.1 GPU-h` CPU/GPU frozen-`h` MoE/MLP probe on `n137a`/`n140a`, then test `--dual-zoom 2` + residual prototype/MoE head + SCIP-inspired LF morphological auxiliary (`S-BIAD452` SCIP reaches `0.827` vs `~0.70` raw DL).

## Parked / Deprioritized Ideas (moved to `TODO.md`)
- **Steerable illumination-physics basis (`9 NA rings + Mie slopes + phase Laplacian`) + stride-1/2 stem + exact $D_4$ equivariance** (high engineering cost; test after N144 shows whether core resolution + nonlinear readout moves lineage accuracy).
- **External 24-subpopulation Cleanet+S-BIAD452 GMM latent marginal-likelihood + 1D-Wasserstein unmeasured matching** (medium-high cost; contingent on whether N142 `mlabel` vs `compl7` leaves ambiguity inside `Mono/Baso/pDC`).
- **Orthogonal nuisance branch + empty-FOV correlation teacher pruning (AGRE-KD + HCD)** (`0 GPU-h` CPU OOF screen can fold into N143 teacher selection).
- **Split `[z_shared, z_LF-only]` multi-donor S-BIAD452 + Cleanet + BSCCM encoder** (test if N143 `S-BIAD452` LODO regularization closes donor gap first).
- **Cross-optical-modality masked DF/Laplacian SSL (`~7 GPU-h`)** (parked after `N129` multi-corpus SSL finishes scoring).
