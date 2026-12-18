# N167 Literature Review (2024–2026)

## 1. Prior Work Check: BSCCM Marker Correlation & Label-Free T/B/NK Accuracy
No 2024–2026 study achieves batch-held-out `r >= 0.80` across all 8 BSCCM surface markers (`min8`, especially `CD19`, `HLA-DR`, `CD56`) from a shared label-free latent:
- **BSCCM multi-task baseline:** Nazir & Behera (2026, [arXiv:2605.14717](https://arxiv.org/abs/2605.14717)) report: *"achieving a 91.3% WBC classification accuracy and a 0.72 Pearson correlation for CD16 expression regression on BSCCM"* (coarse 3-way WBC + myeloid `CD16`, which is already `0.904` in BSCCM E14; no `r >= 0.80` on `CD19`/`HLA-DR`/`CD56`).
- **Metabolic autofluorescence (not label-free brightfield/DPC):** Schmitz et al. (*Front. Bioeng. Biotechnol.*, 2025, [DOI:10.3389/fbioe.2025.1557021](https://doi.org/10.3389/fbioe.2025.1557021)) classify T/B/NK via NAD(P)H/FAD fluorescence lifetimes: *"Random forest models based on OMI classified lymphocytes according to subtype (B, NK, T cell) with 97.8% accuracy"*.
- **Deformability / Holotomography / Brightfield:** Zingman, Guck et al. (2026, [arXiv:2609.07410](https://arxiv.org/abs/2609.07410)) use RT-DC with a CD19/CD3/CD56 panel: *"achieved a balanced accuracy of 97.1% on average over the predefined cell-type classes"*. Holotomography ICK ([Tomocube / AACR 2530](https://www.tomocube.com/appliance/advancing-ick-assay-real-time-label-free-imaging-of-lymphocyte-subsets/)) reports: *"Among the cells classified as 'Others' in stage 2, [CD3, CD19, CD16&CD56] displayed an accuracy of 93.5%."* Brightfield `LymphoMNIST` ([PyPI](https://pypi.org/project/LymphoMNIST/)) classifies *"T4, T8, and B cell types"* (omitting NK/`CD56`), and `S-BIAD452` ([BioImage Archive](https://www.ebi.ac.uk/biostudies/studies/S-BIAD452)) provides 9-marker whole-blood ground truth.

---

## 2. Three Research Axes (2024–2026 Primary Evidence)

### Axis 1: Per-FOV Random Effects / Empirical Bayes Without Grouped Minibatches
Standard NLL mixed-effects losses do not decompose over i.i.d. minibatches ([arXiv:2206.03314](https://arxiv.org/abs/2206.03314): *"Since NLL does not decompose like standard DNN loss functions, the use of SGD with NLL presents some theoretical and implementation challenges"*). Recent 2024–2026 work resolves this without group-clustered samplers (avoiding BSCCM's refuted `FOVBatchSampler`, `K062`/`K081`):
- **Decoupled MCEM (`MC-GMENN`):** [arXiv:2407.01115](https://arxiv.org/abs/2407.01115) (2024) alternates an E-step estimating group random effects with an M-step allowing standard i.i.d. minibatch SGD over fixed effects.
- **Variational / Differentiable Marginal Likelihood:** `TabMixNN` ([arXiv:2512.23787](https://arxiv.org/abs/2512.23787), 2025) implements *"a mixed-effects encoder with variational random effects and flexible covariance structures"* supporting multitask learning; `NGMM` ([arXiv:2604.10976](https://arxiv.org/abs/2604.10976), 2026) *"introduce[s] an efficient optimization procedure that maximizes the approximate marginal likelihood and is differentiable with respect to network parameters"*.
- **Empirical Bayes Deep Priors:** Loaiza-Ganem et al. ([arXiv:2501.17917](https://arxiv.org/abs/2501.17917), 2025) show deep ensembles *"implement an empirical Bayes procedure wherein the prior is learned from the data"*.

### Axis 2: Outer-Annulus Background Subtraction & Multi-Scale Center-ROI Pooling
- **Local Annulus Background Normalization:** Chu et al. (*Photonics Research*, [PRJ-14-9-4210](https://opg.optica.org/prj/abstract.cfm?uri=prj-14-9-4210)) note: *"adopted the local background annulus method to calculate the SNR... to quantitatively evaluate the imaging quality"*, isolating cell-core signal from per-crop illumination pedestals without touching held-out slide statistics (`K048`).
- **Multi-Scale Feature Pooling (No Crop Shrinkage):** Wang et al. (*Sci. Rep.*, 2025, [DOI:10.1038/s41598-025-91720-7](https://doi.org/10.1038/s41598-025-91720-7)) upgrade WBC classification with EfficientNetv2 + *"the atrous spatial pyramid pooling (ASPP) module to increase classification accuracy"*. `MuViT` ([arXiv:2602.24222](https://arxiv.org/abs/2602.24222), 2026) argues *"most vision models operate at a single resolution"* and introduces multi-resolution fusion across spatial scales in microscopy.

### Axis 3: Cross-Family Distillation (`ViT <-> ConvNeXt`), Missing Labels & Harmonization
- **Cross-Architecture Distillation:** `RSD` ([arXiv:2507.21844](https://arxiv.org/abs/2507.21844), 2025) aligns CNN/ConvNeXt and ViT representations by *"reducing the redundant architecture-exclusive information"* via *"cross-architecture invariance maximisation and feature decorrelation objectives"* plus a *"lightweight module that decouples the RSD objective from the student's internal representations"*.
- **Cross-Family Semi-Supervised Co-Teaching:** `CrossNeXt` (*Comput. Med. Imaging Graph.*, 2025, [DOI:10.1016/j.compmedimag.2025.102624](https://doi.org/10.1016/j.compmedimag.2025.102624)) uses *"cross-teaching with pseudo-label generation and intra-batch entropy minimization"* between heterogeneous backbones.
- **Single-Marker / Missing-Label & Multi-Cohort Boundary:** [arXiv:2401.16991](https://arxiv.org/abs/2401.16991) (2024) resists noisy pseudo-labels under partial/single-positive multi-label supervision via category-wise fine-tuning; `No Data Wasted` ([arXiv:2508.11180](https://arxiv.org/abs/2508.11180), 2025/2026) maximizes unlabeled likelihood + *"cross-view mutual information maximization in the shared latent space"* under *"both missing views and missing labels"*. On the `CD56`/`NKT` boundary, Zingman, Guck et al. ([arXiv:2609.07410](https://arxiv.org/abs/2609.07410), 2026) resolve *"B cells (CD19+, CD3-, CD56-), T cells (CD3+, CD19-, CD56-), and NK cells (CD56+, CD3-)"* using a **multi-label** formulation that captures composite states rather than forcing mutually exclusive classes.

---

## 3. Concrete, Non-Declined Proposals for `N167`

### Idea 1: Epoch-EM / Variational Per-FOV Random-Effects Denoising with i.i.d. Sampling
- **Mechanism:** Keep pure i.i.d. sampling (no `--fov-batch`). Maintain per-FOV marker intercepts `u_{fov,m}` updated at each epoch boundary (or slow EMA) via closed-form Empirical Bayes shrinkage `u_{fov,m} = (tau_m * sum_{i in fov}(y_{i,m} - f_theta(x_i)_m)) / (n_fov * tau_m + 1)` (`arXiv:2407.01115` E-step / `arXiv:2512.23787`), while `f_theta` trains with i.i.d. minibatches against `y_{i,m} - u_{fov,m}`. At test time, `u = 0`.
- **Bottleneck Addressed:** `N159–N166` all trained on uncorrected per-FOV `v10` targets (`attempts.md`), absorbing FOV-level stain/illumination drift into `CD19`, `HLA-DR`, and `CD123` errors without suffering `FOVBatchSampler`'s rare-cell batch collapse (`K062`).
- **Expected Gain:** `+0.015–0.030` on `min8` (`CD19`) and `+0.010–0.025` on `HLA-DR`/`CD123`.
- **Cheapest Falsifier & Cost:** 1-fold (`b1->b0`) run on `N159 ConvNeXt-B` with epoch-EB `u_{fov,m}` vs baseline (`~2.5 GPU-h`). Kill if `CD19 r` gain `< +0.010`. **Build cost:** Low (~80 LOC).

### Idea 2: Per-Image Outer-Annulus Background Subtraction + Full-Res Concentric Feature-Map Pooling
- **Mechanism:** Strictly per-cell-image (zero test-slide leakage, respecting `K048`): subtract robust trimmed-mean/median of the outer border annulus (`r > R_cell`) per channel on each crop (`PRJ-14-9-4210`). Keep full crop resolution (avoiding `N160`'s failed `64px` `dual_zoom=2` input and `HierLymphHead`), and replace global avg-pool on the final backbone feature map with **Concentric Multi-Scale ROI Pooling** (learned attention over tight-center nuclear/granule ROI + cell-body ROI + outer-annulus residual, inspired by `ASPP`/`MuViT`).
- **Bottleneck Addressed:** Raw 24-ch crops + uniform pooling mix background pedestals into faint lymphocyte membrane/granule cues (`CD19`, `CD56`, `pair_T_NK`).
- **Expected Gain:** `+0.010–0.025` `min8`, `+1.5–3.0 pp` `NK` / `pair_T_NK`.
- **Cheapest Falsifier & Cost:** 1-fold (`b1->b0`) ablation on `N159` testing (a) per-image annulus subtraction (`~2 GPU-h`), then (b) concentric feature-map ROI pooling (`~2.5 GPU-h`). **Build cost:** Low–Medium (~120 LOC).

### Idea 3: Cross-Family RSD + Category-Gated Consistency on Unlabeled Source-Draw BSCCM Cells
- **Mechanism:** Use the ~85% unlabeled **source-draw** BSCCM cells (strictly excluding test-draw per `GOAL.md`) for bidirectional/teacher-student distillation between `ConvNeXt-B` (`N159+N165`) and `SuperBloom-L`/`DinoBloom-L` (`N161`/`N163`). Align shared latents via decoupled **Redundancy Suppression Distillation (RSD)** (`arXiv:2507.21844`, invariance + feature decorrelation) and **confidence-gated consistency + intra-batch entropy minimization** (`CrossNeXt`, `arXiv:2401.16991`), keeping `lin_pos_w_cap=35.0` and omitting `N166`'s harmful ViT lymphocyte contrastive loss.
- **Bottleneck Addressed:** Unlabeled source-draw BSCCM cells (~85%) are unused, and `N159–N166` only combined `ConvNeXt` and `ViT` via uncalibrated post-hoc logit averaging.
- **Expected Gain:** `+0.020–0.040` on `min8` (`CD19`), `+2–4 pp` `clean_bal`.
- **Cheapest Falsifier & Cost:** 1-fold (`b1->b0`) offline RSD + masked consistency from frozen `N161+N163` ViT teachers into `N159 ConvNeXt-B` on labeled + unlabeled `b1` cells (`~4–5 GPU-h`). **Build cost:** Medium (~150 LOC).

### Idea 4: Guck RT-DC 6-Lineage (`NK+Baso`) Multi-Label Integration with FiLM Adapters & Cohort Calibration
- **Mechanism:** Add the 6-lineage Guck RT-DC (`NK+Baso`) dataset ([arXiv:2609.07410](https://arxiv.org/abs/2609.07410)) with per-cohort FiLM/affine adapters (avoiding `K046` naive shared-row transfer) and **multi-label** readout heads (accommodating `CD56+ CD3+` NKT overlap without hand-coded BSCCM exclusivity priors forbidden by `K005`), plus temperature/prior calibration per cohort.
- **Bottleneck Addressed:** `N159–N166` omitted the Guck RT-DC `NK+Baso` pack and used uncalibrated uniform logits, leaving `pair_T_NK = 0.8728 < 0.885` and `CD56` weak.
- **Expected Gain:** `+1.5–3.0 pp` `pair_T_NK` (clearing `0.885`), `+0.015–0.025` `CD56`/`min8`.
- **Cheapest Falsifier & Cost:** 1-fold (`b1->b0`) `N159` + Guck RT-DC pack with FiLM adapter and multi-label calibrated head (`~3.5 GPU-h`). **Build cost:** Medium (~120 LOC).
