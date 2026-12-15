# Outsider First-Principles Proposal: 24-ch LED Alignment & 6-Lineage Classification

## 1. First-Principles Diagnosis
From `GOAL.md`, `attempts.md`, and `declined.md`, the stalemate (`min8 = 0.4128–0.4406` vs `0.80`; `CD19 0.376`, `HLA-DR 0.491`, `CD56 0.543`, `CD123 0.635`; `B 40.8%`, `NK 62.9%`) stems from three structural mismatches:
1. **Optical/spatial mismatch**: Raw 24-ch Cartesian crops mix cell-intrinsic physics (phase `phi`, darkfield scatter) with FOV background, neighbors, and arbitrary cell rotation.
2. **Marginal single-stain confounding**: BSCCM observes one marker per cell. Unweighted `asinh` regression forces the latent to predict FOV offsets and myeloid autofluorescence, starving `T/B/NK` boundaries.
3. **Lowest-common-denominator sharing**: Co-training BF-only cohorts (`LymphoMNIST` 95.3%) with 24-ch BSCCM pulls shared features toward brightfield, underusing phase/darkfield cues.

## 2. Five Bold, Non-Declined Proposals

### 1) Physics-Canonical Optical Stem + Cell-vs-Annulus Polar Encoder *(contradicts raw 24-ch Cartesian full-FOV input)*
- **Mechanism**: Replace raw 24-ch inputs with a deterministic **per-image** optical stack (zero batch/test leakage): (a) *Annulus-normalized Brightfield* `-log(I_BF / mean(I_annulus))` using only each crop's outer ring (`r > R_cell`), removing FOV drift without `--decomp-sources` (`K058`) or `FOVBatchSampler` (`K062`); (b) *2D DPC & Tikhonov Quantitative Phase* (`DPC_x, DPC_y, phi`) for dry-mass/nuclear contours; (c) *High-NA Darkfield Mean & Azimuthal Scatter Anisotropy* for chromatin/granule texture. Encode only the centered cell (`r <= R_cell`) in `D4`-equivariant / log-polar `(r, theta)` coordinates, with a probe penalty ensuring `z` cannot predict outer-annulus residuals.
- **Expected gain**: Drops `slide_ctrl` confounding; `+0.04–0.08` `min8`, `+0.05–0.09` `CD19`/`HLA-DR`, `+8–12 pp` `B/NK`.
- **Cheapest falsifier + GPU-h**: 1-fold (`b10`) ConvNeXt-B probe (30 ep) on the 8-ch optical stack vs raw 24-ch. Falsified if `min8 < +0.015` or `slide_ctrl` fails to drop. **4–6 GPU-h**.
- **Build cost**: Low (~150 LOC PyTorch stem).

### 2) Morphology-Matched Negative Reweighting + Autofluorescence-Orthogonal Calibration *(contradicts unweighted regression & raw logit decoding)*
- **Mechanism**: Under i.i.d. batches (preserving `CD123+` diversity; no Rank-N-Contrast `K053`): (a) weight negative cells for marker `m` by kernel similarity to marker-`m` positives in detached coarse-morphology space (`CD45/CD14/CD16`), focusing `CD19`/`CD56` gradients on `T/B/NK` lymphocytes rather than ~80% myeloid negatives; (b) penalize `Corr(y_hat_m, s_gran)^2` within negatives so `CD56`/`CD19` cannot exploit myeloid autofluorescence; (c) calibrate the 8 heads via training-control + external-cohort temperature/prior scaling before 6-lineage decoding.
- **Expected gain**: `+0.05–0.10` `CD19`/`CD56`, `+10–15 pp` `B/NK`, `+0.06` `macro_prauc`.
- **Cheapest falsifier + GPU-h**: Fine-tune a Stage-1 checkpoint on `b10` (10 ep) adding reweighting + negative decorrelation. Falsified if `CD19`/`CD56` or `T/B/NK` F1 gains `< +0.02`. **3–4 GPU-h**.
- **Build cost**: Low (~120 LOC loss/calibration).

### 3) Joint-Cohort Manifold EM with Training-FOV Random Effects *(contradicts independent scalar regression & slide subtraction)*
- **Mechanism**: Respecting `K005/A5` and `K057`, fit a `K~20` GMM `P_ext(y_1:8)` strictly on **external jointly-measured cohorts** (`Cleanet`, `S-BIAD452`) with per-dataset affine adapters (`K046`). On BSCCM single-stain slides (training FOV `f`), model `y_{i,m} = sum_c q(c|z_i) * mu_{c,m} + Delta_m(z_i) + delta_{f(i),m} + eps`, updating training-only FOV offsets `delta_{f,m} ~ N(0, tau_m^2)` per epoch via Empirical Bayes under i.i.d. batches (`delta = 0` at test). Conditioning on `q(c|z_i)` preserves true slide composition differences (`K058`) while isolating FOV drift.
- **Expected gain**: Transfers 8-marker covariance and unconfounds `CD123`/`HLA-DR`/`CD19`: `+0.05–0.10` `min8`.
- **Cheapest falsifier + GPU-h**: Offline EM probe on frozen `b10` embeddings, then 1-fold polish. Falsified if `min8` or `CD123`/`HLA-DR` beats MSE by `< +0.015`. **1 + 5 GPU-h**.
- **Build cost**: Medium (~250 LOC GMM + EB buffer).

### 4) Cross-Angle Optical Self-Distillation (Phase <-> High-NA Darkfield I-JEPA) *(contradicts pixel-MAE SSL & non-SSL LED dropout)*
- **Mechanism**: On training-batch BSCCM cells only (no test leakage, no virtual-stain pixel synthesis), split the 24 LEDs into **Phase** (`V_phase`: BF + low-NA DPC) and **Scatter** (`V_scatter`: high-NA darkfield). Pretrain an EMA latent I-JEPA + VICReg student-teacher predicting `V_scatter` tokens from `V_phase` (and vice versa), capturing chromatin/granules without collapsing rare `CD123+` modes. Fine-tune on **all 24 LEDs** (no `--led-drop`, avoiding `K075`).
- **Expected gain**: `+0.04–0.08` `CD19`/`CD56`/`CD123`, `+6–10 pp` `T/B/NK`.
- **Cheapest falsifier + GPU-h**: 25-ep inductive SSL on `b0` train + frozen MLP probe on `b0->b1` vs MAE/ImageNet. Falsified if `min8` gains `< +0.025`. **8–10 GPU-h**.
- **Build cost**: Medium (~300 LOC SSL loop).

### 5) Asymmetric Privilege Distillation (BF Teacher -> 24-ch Student) *(contradicts symmetric multi-corpus sharing)*
- **Mechanism**: Train a **BF-only lymphocyte classifier** on `LymphoMNIST + S-BIAD452(BF) + S-BIAD505 Panel A` (scenes `0..71` only, `K078`). Align BSCCM's BF LED subset via a Sinkhorn/FiLM adapter (`K046`) to generate confidence-gated `T/B/NK` pseudo-posteriors on BSCCM lymphocytes, and distill into a **full 24-ch student** alongside BSCCM markers. Only the 24-ch student runs at inference.
- **Expected gain**: Bridges `95.3% -> 40.8%` `B`-cell gap: `+15–22 pp` `B`, `+0.05–0.09` `CD19`.
- **Cheapest falsifier + GPU-h**: Verify Sinkhorn BF alignment on `N156`, then 15-ep `b10` gated distillation into ConvNeXt-B. Falsified if `B` gains `< +5 pp` or `CD19 < +0.02`. **5–6 GPU-h**.
- **Build cost**: Medium (~200 LOC adapter + KL loss).

## 3. Execution Order
1. **Ideas 1 + 2 (7–10 GPU-h)**: Low-LOC, stack cleanly on `b10` to remove FOV-offset and autofluorescence shortcuts.
2. **Idea 3 (6 GPU-h)**: Joint-cohort GMM + Empirical Bayes FOV residual for `CD123`/`HLA-DR`.
3. **Ideas 4 + 5 (13–16 GPU-h)**: Cross-angle SSL + BF->24-ch distillation toward `r >= 0.80`.
