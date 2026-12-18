# Outsider Solver Report — N167 (`min8 >= 0.80` & `T vs B vs NK` Separation)

## 1. First-Principles Diagnosis

Across `N159–N166`, the central paradox is stark: models already separate lymphocytes well (`N165` `T vs B AUROC = 0.9067`; `N161`/`N163` `LymphoMNIST = 97.1%`), yet `CD19` Pearson `r` stalls at `0.4426–0.4444` (`HLA-DR = 0.4835`, `CD56 = 0.543`, `CD123 = 0.556–0.635`), far from `0.80`.

Why? All 8 stalled attempts shared four structural assumptions plus a readout-metric mismatch:
1. **Raw 24-ch full-crop inputs:** Conflate LED/slide illumination drift with subtle intracellular refractive/granule scattering that separates T, B, and NK cells.
2. **Uncorrected per-FOV `v10` regression targets (`zero --fov-re`) + myeloid-dominated optimization:** ~85–95% of cells are negative for `CD19`/`CD56`/`CD123`; FOV staining noise in the negative tail plus large gradients from high-SNR `CD14`/`CD16` (`r = 0.84–0.90`) drown rare-marker directions in the shared latent.
3. **Omitted 6-lineage Guck RT-DC (`NK+Baso`) & independent marker heads:** Missing direct label-free `NK`/`Baso` morphology and ignoring empirical joint-marker correlations learnable from external jointly-measured cohorts (`Cleanet`, `S-BIAD452`).
4. **Uncalibrated uniform-logit ensembling without unlabeled distillation:** Leaves `ConvNeXt` (best continuous calibration) and `ViT` (best lymphocyte geometry) uncalibrated and wastes ~85% unlabeled source-draw BSCCM cells.
5. **Rank-to-linear mismatch & unverified noise ceiling:** High AUROC is rank-invariant, whereas Pearson `r` is crushed by miscalibrated negative-tail variance and uncorrected label noise.

---

## 2. Five Concrete, Non-Declined Proposals

### P1. Deterministic Optical-Physics Decomposition + Per-Crop Local-Ring Decoupling
- **Mechanism:** At full crop resolution (avoiding `N160`'s harmful `64px` `dual_zoom=2`), transform raw 24-ch inputs deterministically into physical channels: multi-axis quantitative differential phase contrast (`qDPC`), brightfield attenuation, and radial darkfield scattering bands (separating low-angle size from high-angle intracellular granule/chromatin scatter). Pair with per-crop cell segmentation to extract cell-interior radial texture and subtract each crop's own cell-free ring background (strictly per-image, avoiding `K048` test-slide calibration).
- **Why it moves the bottleneck:** T, B, and NK lymphocytes share similar outer size/shape; discriminative signal lives in intracellular granules (NK) and nuclear/ER scattering (`CD19`/`CD56`/`CD3`), currently masked by global LED/background variance.
- **Expected gain:** `+0.03–0.06` `min8` (`CD19`/`HLA-DR`/`CD56`); `+0.02–0.04` `pair_T_NK` AUROC and `NK` recall.
- **Cheapest falsifier + GPU-h:** Single-split (`b01`) `ConvNeXt-B` (`lin_pos_w_cap=35.0`) comparing raw 24-ch vs optical-decomposed + per-crop ring-subtracted channels (`~4 GPU-h`). Falsify if `CD19 r` and `pair_T_NK` fail to improve by `> +0.015`.
- **Build cost:** Low-Medium (1–2 days; deterministic PyTorch optical/radial transforms).

### P2. Source-Draw `--fov-re` Target Denoising + Two-Part Hurdle Readout + Smooth-Minimax DRO
- **Mechanism:** On the **source draw only**, estimate and residualize per-FOV random effects (`--fov-re`) on `v10` training targets (keeping standard random batch sampling, NOT `FOVBatchSampler` `K062`, and keeping `targets_v5cx_v10.npz` untouched at test). Replace plain linear heads from the shared latent with a **Two-Part Hurdle readout** `E[y|z] = P(marker+|z) * mu_pos(z)` trained under **Smooth-Minimax Group-DRO** across the 8 markers (keeping `lin_pos_w_cap=35.0` per `N164`).
- **Why it moves the bottleneck:** Strips FOV staining drift from training gradients, stops `85–98%` negative-tail noise from corrupting `CD19`/`CD56`/`CD123` slopes, and shifts shared-latent capacity from already-solved `CD14`/`CD16` toward `min8`.
- **Expected gain:** `+0.04–0.08` `min8`; cleaner positive/negative boundary on `B` and `NK`.
- **Cheapest falsifier + GPU-h:** Ablate `--fov-re` + Two-Part Hurdle + Smooth-Minimax DRO on `N159` `ConvNeXt-B` on 1 split (`~6 GPU-h`). Falsify if `CD19` (`0.4426`) and `HLA-DR` (`0.4835`) do not gain `> +0.02`.
- **Build cost:** Low (1 day; source-only mixed-effects preprocessing + loss/head swap).

### P3. 6-Corpus Alignment (+Guck RT-DC `NK+Baso`) & Learned External Joint-Marker Prior
- **Mechanism:** Add the omitted 6-lineage Guck RT-DC (`NK+Baso`) corpus via per-corpus FiLM adapters (avoiding `K046` naive shared-row transfer and `K078` excluded sets) alongside BSCCM, S-BIAD452, Cleanet, LymphoMNIST, and BBBC045. Learn an empirical joint-marker covariance/factor model strictly from external jointly-measured datasets (`Cleanet`, `S-BIAD452`, Guck RT-DC) — zero hand-coded BSCCM priors (`K005`/`A5`) — and use it to supervise unmeasured marker co-variation and structure a shared `[z_lineage, z_state]` latent.
- **Why it moves the bottleneck:** Supplies direct label-free `NK`/`Baso` (`CD56`/`CD123`-linked) variation and injects learned cross-marker constraints (`CD19`/`HLA-DR`, `CD56`/`CD3`) to stabilize low-SNR markers.
- **Expected gain:** `+0.03–0.05` `min8` (`CD56`, `CD123`, `CD19`); pushes `pair_T_NK` past `0.885` (`N165` was `0.8728`).
- **Cheapest falsifier + GPU-h:** Add Guck RT-DC (`NK+Baso`) with a FiLM adapter to `N159` on 1 split (`~8 GPU-h`). Falsify if `pair_T_NK` stays `< 0.880` and `CD56`/`CD123` gain `< +0.01`.
- **Build cost:** Medium (2–3 days; Guck RT-DC ingestion + FiLM adapter + learned external covariance loss).

### P4. Calibrated Cross-Family Co-Distillation on ~85% Unlabeled Source-Draw BSCCM Cells
- **Mechanism:** Train diverse teachers on source-draw + external corpora (`ConvNeXt-B` with P1–P3 + `SuperBloom-L`/`DinoBloom-L` without `N166` SupCon or `K075` `--led-drop 0.2`), fit temperature + affine calibration strictly on **source-draw OOF folds**, and generate uncertainty-weighted consensus pseudo-labels on the **~85% unlabeled source-draw BSCCM cells** (inductive: test batch excluded). Distill this cross-family consensus into **ONE shared-latent student encoder** (`GOAL.md` single-encoder constraint) alongside source-draw SSL.
- **Why it moves the bottleneck:** Transfers ViT's `97.1%` lymphocyte geometry and ConvNeXt's continuous calibration into one unified latent while exploiting `~6x` more source-draw cells across rare `CD19`/`CD56`/`CD123` states.
- **Expected gain:** `+0.03–0.06` `min8` (single student) and `+0.02–0.04` `clean_bal`.
- **Cheapest falsifier + GPU-h:** Distill source-OOF-calibrated `N159` + `N161` + `N163` predictions on the ~85% unlabeled source-draw cells into a `ConvNeXt-B` student on 1 split (`~12 GPU-h`). Falsify if student fails to beat both `N159` (`0.4426`) and uniform `N159+N161` ensembling on `min8` and `clean_bal`.
- **Build cost:** Medium (2 days; OOF calibration + unlabeled source-draw inference + distillation).

### P5. Source-Draw Noise-Ceiling Audit & Nonlinear Conditional-Expectation Decoder (`E[y | z]`)
- **Mechanism:** First, run an **inductive noise-ceiling audit** on source-draw `v10` targets: quantify within-lineage / per-FOV variance of `CD19`, `HLA-DR`, `CD56`, and `CD123` to compute the theoretical upper bound on Pearson `r` achievable by an oracle classifier on uncorrected `v10` labels. Second, replace linear readouts from the shared latent `z` with a small monotonic/MLP conditional-expectation decoder calibrated on source-draw OOF folds to match `v10`'s bimodal zero-inflated conditional distribution (preserving one shared latent `z` -> marker decoders).
- **Why it moves the bottleneck:** Directly resolves the `0.907` AUROC vs `0.44` Pearson `r` gap (non-linear rank-to-`asinh` mapping) AND reveals early whether `min8 >= 0.80` is physically/statistically blocked by raw `v10` test-FOV assay noise rather than encoder capacity.
- **Expected gain:** `+0.02–0.05` `min8` from nonlinear OOF calibration; decisive diagnostic clarity on the `0.80` feasibility boundary.
- **Cheapest falsifier + GPU-h:** Source-draw variance-component / oracle-AUROC simulation + 1-split nonlinear decoder probe on frozen `N159` latents (`< 2 GPU-h`). Falsify calibration if `CD19 r` gains `< +0.01`; if oracle `r` ceiling on uncorrected `v10` is `< 0.80`, report exact gap for user metric review.
- **Build cost:** Low (`< 1 day`).

---

## 3. Recommended Sequence (Cheap Gates First)
1. **P5 Audit (`< 2 GPU-h`)** -> verify `v10` theoretical ceiling and nonlinear decoder gain on frozen latents.
2. **P1 + P2 (`~10 GPU-h`)** -> fix inputs (`qDPC`/scattering + local ring) and targets/loss (`--fov-re` + Hurdle + DRO).
3. **P3 (`~8 GPU-h`)** -> add Guck RT-DC (`NK+Baso`) + learned external joint-marker prior.
4. **P4 (`~12 GPU-h`)** -> distill calibrated cross-family consensus over ~85% unlabeled source-draw BSCCM cells into one shared-latent student.
