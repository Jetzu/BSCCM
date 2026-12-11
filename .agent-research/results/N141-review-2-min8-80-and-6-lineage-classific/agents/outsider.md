# Outsider Solver Analysis (N141 Review: 6-Lineage Classification + `min8 >= 0.80`)

## Reframing From Scratch: Why the Repo Is Stuck at `min8 ~ 0.41` and `bal_acc6 = 0.662`

Inspecting the pipeline (`train_lf.py`, `bsccm/data.py`, `bsccm/gpu_norm.py`, `bsccm/lineage.py`, `bsccm/ssl.py`, `bsccm/coexp.py`, `scripts/pack_sbiad452.py`) from outside reveals **four structural bottlenecks** baked into the repo's habitual framing:

1. **Optical physics is discarded at layer 0.** 23 directional/radial LED images + DPC phase are stacked as 24 raw channels, globally `s_c`-scaled, restricted to 1 anti-diagonal reflection (`diag_aug`) instead of full $D_4$, blurred by `SIGReg` (`sigma <= 0.8`), fed into a **stride-4 4×4 patchify ConvNeXt stem**, and collapsed by **Global Average Pooling (`num_classes=0`)**. Coarse markers (`CD16` `.904`, `CD14` `.844`) survive; fine sub-micron chromatin/granule cues separating **B (`CD19`), T (`CD3`), NK (`CD56`), and Baso/pDC (`CD123`)** do not.
2. **1-of-8 partial-label geometry is wasted.** Single-antibody slides measure 1 marker per cell (`~1–2` `CD19+` and `~0–1` `CD123+` cells per `bs=256` batch!), leaving 92–98% of `CD19`/`CD123` gradients on negative noise, while `CD3+`, `CD14+`, `CD16++`, and pooled `grp:*` slides give **zero credit** to `CD19`/`CD56`/`CD123`. Meanwhile `N140` used 6 **independent 1-vs-rest binary focal heads** with a 2-component GMM on trimodal `CD16` (conflating `CD16+` NK/Monocytes with Neutrophils) and ignored `grp:*` slides.
3. **Linear readout conflict on multimodal markers.** `model['reg'] = nn.Linear(NF, 13)` forces `HLA-DR` (high on the disconnected union **B + Mono + pDC**) and `CD19` (high only on **B**) to be linear functions of the same latent `h`, pulling B cells and Monocytes together along an `HLA-DR` axis.
4. **Single-donor BSCCM confounding vs. poisoned 3-ch joint training.** BSCCM `b1to0`/`b0to1` trains on **one blood draw**. Multi-donor external datasets (`Cleanet` 7-marker, `S-BIAD452` 9-marker) only have 3 BF/SSC channels; feeding them into the **same** full latent + `reg` (`N128/N132`) teaches the encoder to drop 24-ch-only `CD19`/`CD56` cues (`CD19` collapsed to `.139–.165`).

---

## Six Concrete Outsider Solutions

### Idea 1 — Steerable Illumination-Physics Basis + High-Res Stride-1/2 Stem + Full $D_4$ Symmetry `[CONTRADICTS CURRENT INPUT/ARCH HABIT]`
*Directly contradicts feeding 24 raw `GPUNorm` channels into a stride-4 ConvNeXt with only 2-view `diag_aug`.*
- **Mechanism:**
  1. Transform the 24 raw channels on-GPU into a **steerable optical-physics tensor**: (a) Brightfield (`ch 0`), DPC phase (`dpc`), and local phase Laplacian $\nabla^2 \phi$ (cell-internal chromatin/granule contrast, invariant to draw-level phase offset); (b) **9 rotation-invariant radial darkfield NA rings** (`DF_50..DF_90`) + **cross-NA log-scattering slopes** (`log(DF_85/DF_55)`, `log(DF_75/DF_50)` = Mie organelle-size spectrum invariant to global intensity drift); (c) **steerable DPC/DF directional invariants** (gradient magnitude $|\nabla I_{\text{DPC}}|$, structure-tensor eigenvalues $\lambda_1, \lambda_2$, and normalized `DF` anisotropy).
  2. Unlock **all 8 $D_4$ rotations/flips** during training and **8-view $D_4$ TTA** at eval (rotating scalar fields + transforming directional DPC vectors cleanly).
  3. Replace ConvNeXt's `4×4 stride-4` patchify stem with a **stride-1 → stride-2 residual micro-texture stem** (`3×3` convs preserving `0.3–1.0 μm` chromatin and granule texture) and replace `GAP` with **4-query Cross-Attention Pooling** (`core`, `cytoplasm`, `membrane`, `background`) so corner RBCs/debris don't dilute small lymphocytes.
- **Why it solves the root problem:** Preserves the exact high-NA Mie scattering & sub-micron nuclear phase textures that separate B vs. T vs. NK vs. pDC, removes draw-level intensity/offset drift via per-cell NA ratios and Laplacians, and multiplies effective sample diversity 4× via full $D_4$.
- **Expected gain:** `+0.03 to +0.06` on 6-lineage `bal_acc6` (especially `B` and `NK`); `+0.04 to +0.08` single-model `min8`.
- **Cheapest falsifier (+ GPU-h):** Swap in the physics-basis transform + stride-1/2 stem + 8-way $D_4$ on `N137-A` `ConvNeXt-B` (`b1to0` + `b0to1`, 1 seed, 10 epochs). **~3.5 GPU-h.** Falsified if `CD19`, `CD56`, and `B/T/NK` AUROC fail to beat `N137-A` on both draws.
- **Build cost:** Low–medium (~150 LOC in `bsccm/gpu_norm.py` + custom stem/pool in `train_lf.py`).

### Idea 2 — External-Joint-Mixture Partial-Label Marginal Likelihood + Non-Linear Prototype-Residual Readout `[CONTRADICTS BINARY-GATE FOCAL & LINEAR `reg` HABIT]`
*Directly contradicts (a) `N140`'s 6 independent 1-vs-rest binary focal heads on hard GMM thresholds, (b) linear `nn.Linear(NF, 13)` on `h`, and (c) `N135`'s post-hoc GMM on shrunk `E[y|x]` predictions.*
- **Mechanism:**
  1. Strictly on **external jointly-measured datasets** (`Cleanet HD PBMC` 7-marker + `S-BIAD452` 9-marker, rank-quantile matched to BSCCM source-draw marginals — zero test-draw data, zero hand-coded rules), fit a **$K \approx 24$-component continuous GMM** $p_{\text{ext}}(y) = \sum_{c=1}^K w_c \mathcal{N}(y; \mu_c, \Sigma_c)$ capturing real multi-marker subpopulations (`CD4/CD8 T`, `B`, `NK_dim/bright`, `Mono classical/non-classical`, `Neutro`, `Eos`, `Baso`, `pDC`).
  2. From the shared latent $z$, predict a **$K$-subpopulation softmax** $\pi_\theta(c \mid z)$. On any BSCCM cell $i$ with observed marker $m_i$ (or pooled `grp:*`), optimize the **exact 1D marginal log-likelihood** $-\log \sum_{c=1}^K \pi_\theta(c \mid z) \mathcal{N}(y_{i,m_i}; \mu_{c,m_i}, \sigma_{c,m_i}^2)$ end-to-end!
  3. Decode **6-lineage probabilities** by summing $\pi_\theta(c \mid z)$ over the 6 Cleanet/S-BIAD452-defined lineage clusters, trained jointly with S-BIAD452/Cleanet CE and **logit adjustment** (`-τ log π_train(ℓ)`) for rare `Baso/pDC`, `B`, `NK` recall — kept **strictly off** continuous regression gradients (`K065`).
  4. Decode **8 continuous markers** via a **Mixture-of-Prototypes + 2-layer MLP residual** $\hat{y}_m(z) = \sum_c \pi_\theta(c \mid z)\mu_{c,m} + g_m(z, \pi_\theta(\cdot \mid z))$ instead of `nn.Linear(NF, 13)`.
- **Why it solves the root problem:** Every `CD3+`, `CD14+`, `CD16++`, and `grp:CD3/CD19/CD56` cell now supplies exact probabilistic negative/positive supervision to `CD19`, `CD56`, and `CD123` without hand-coded exclusivity rules or brittle `CD16` 2-GMM thresholds; meanwhile the non-linear prototype decoder resolves the `HLA-DR` (`B+Mono+pDC`) vs. `CD19` (`B`) linear-separability conflict.
- **Expected gain:** `+0.04 to +0.08` on `bal_acc6` and `15-pair AUROC`; `+0.05 to +0.10` on `HLA-DR` and `+0.03 to +0.06` on `CD19`/`CD56`/`CD123`.
- **Cheapest falsifier (+ GPU-h):** Fit the 24-GMM on Cleanet+S-BIAD452 (CPU, 2 min) and run on `N137-A` `ConvNeXt-B` (`b1to0` + `b0to1`, 1 seed). **~3.0 GPU-h.** Falsified if `bal_acc6`, `HLA-DR`, and `CD19` do not beat both `N137-A` and `N140`.
- **Build cost:** Medium (~200 LOC in `bsccm/joint_prior.py` + decoder head).

### Idea 3 — Split Shared vs. LF-Only Latent $z = [z_{\text{shared}}, z_{\text{LF-only}}]$ Across Multi-Donor S-BIAD452 + Cleanet + BSCCM `[CONTRADICTS SHARED-`reg` JOINT TRAINING]`
*Directly contradicts `N128`/`N132`'s practice of forcing 3-ch Cleanet/S-BIAD452 images through the full encoder and `reg` head (`CD19` dropped to `.139–.165`).*
- **Mechanism:**
  1. Partition the shared latent $z = [z_{\text{shared}}, z_{\text{LF-only}}]$ (e.g., `256 + 256` dims).
  2. **$z_{\text{shared}}$** trains across **all ~6–8 blood draws simultaneously** (BSCCM source draw via a 3-ch `BF + high-NA DF` projection + `S-BIAD452` donors + `Cleanet` donors), with **multi-donor CORAL / IRM** across the external donors and joint 6-lineage + shared-marker supervision.
  3. **$z_{\text{LF-only}}$** receives gradients **ONLY from BSCCM's 24-channel inputs** (zero 3-ch Cleanet/S-BIAD452 gradients!) with a cross-covariance decorrelation penalty against $z_{\text{shared}}$.
  4. Both `[z_shared, z_LF-only]` concatenate into the single shared latent feeding BSCCM's marker and lineage heads.
- **Why it solves the root problem:** Solves BSCCM's 1-donor training blindness by importing genuine cross-donor leukocyte invariance from 6+ external blood draws in $z_{\text{shared}}$, while completely shielding 24-ch darkfield/DPC `CD19`/`CD56` features in $z_{\text{LF-only}}$.
- **Expected gain:** `+0.02 to +0.04` cross-draw `min8` & `mean8`, plus reduced `b1to0`/`b0to1` variance.
- **Cheapest falsifier (+ GPU-h):** Run `N137-A` `ConvNeXt-B` (`b1to0` + `b0to1`, 1 seed) with `z_shared` (`256d`, S-BIAD452 + Cleanet + BSCCM) + `z_LF-only` (`256d`, BSCCM-only). **~4.0 GPU-h.** Falsified if `CD19` regresses vs. `N137-A` or cross-draw `bal_acc6`/`min8` fails to improve.
- **Build cost:** Low (~100 LOC in `train_lf.py`).

### Idea 4 — Marker-Stratified Batching + FIFO-Queue Contrastive/Pearson Loss + Source-Draw 1D-Wasserstein Marginal Matching `[CONTRADICTS RANDOM `bs=256` & UNMEASURED-MASK IGNORANCE]`
*Directly contradicts random `bs=256` sampling (~0–2 positives/batch for `CD123`/`CD19`) and discarding the exact source-draw marginal distribution on the 11/12ths of cells lacking marker $k$.*
- **Mechanism:**
  1. **Marker-Stratified Slide-Mixed Sampler:** Sample uniformly across random FOVs (never grouping by FOV like `K062`) while ensuring **$\ge 16$ positive and $\ge 48$ negative cells for every marker** in each step (using exact inverse-propensity weights on MSE).
  2. **FIFO-Queue ($Q=4096$) Asymmetric Batch-Pearson + SupCon Loss:** Maintain a detached queue of recent source-cell predictions/embeddings and optimize scale/offset-invariant `1 - Pearson_r` + positive-vs-negative SupCon on `z` for rare markers (`CD19`, `CD123`, `CD56`, `HLA-DR`), eliminating `N140`'s `bs=256` ranking gradient noise.
  3. **Source-Draw 1D-Wasserstein Quantile Matching:** Because all single-stain slides in `b_src` are aliquots of the **same blood draw**, match the sorted predictions of unmeasured marker $k$ (`Mk[:, k] == 0`) to the empirical quantiles of measured `Y[Mk[:, k] == 1, k]` on `b_src`.
- **Why it solves the root problem:** Prevents rare-marker predictions from collapsing toward the negative mode on unmeasured slides and aligns training gradients directly with `Pearson r` on `CD19`/`CD123`/`CD56` without noisy `~1`-positive minibatches.
- **Expected gain:** `+0.03 to +0.06` on `min8` (`CD19`, `CD123`, `CD56`), `+0.02 to +0.04` on `B`/`NK`/`Baso` recall.
- **Cheapest falsifier (+ GPU-h):** Apply stratified sampler + queue `1 - r` + 1D-Wasserstein marginal matching on `N137-A` `ConvNeXt-B` (`b1to0` + `b0to1`, 1 seed). **~2.5 GPU-h.** Falsified if `CD19` and `CD123` do not beat `N137-A`.
- **Build cost:** Low (~120 LOC: weighted sampler, FIFO queue, `torch.sort` 1D Wasserstein).

### Idea 5 — Cross-Optical-Modality Masked Reconstruction + Physical Draw-Shift SSL `[CONTRADICTS BLURRED `SIGReg` SSL]`
*Directly contradicts `bsccm/ssl.py`'s `SIGReg` SSL, which applies `sigma <= 0.8` Gaussian blur and enforces invariance across blurred/channel-dropped views — washing out sub-micron chromatin/granule texture.*
- **Mechanism:**
  1. Pretrain a **full-resolution 128×128 U-Net / ConvNeXt-FPN** (strictly excluding the held-out test draw!) on **Cross-Modality Masked Optical Prediction**: given `BF + low-NA DF (50..60)`, reconstruct **masked `high-NA DF (75..90)` rings and `DPC phase Laplacian` ($\nabla^2 \phi$)** pixel-for-pixel (and vice versa).
  2. Inject **physical draw-shift perturbations** (differential NA defocus PSF, global phase-to-scattering ratio scaling, residual crop background tilt) as nuisance perturbations whose effect the decoder predicts or the bottleneck strips.
- **Why it solves the root problem:** Forcing the backbone to predict high-angle darkfield Mie scattering from brightfield/phase compels it to encode **sub-wavelength chromatin clumping and cytoplasmic granules** at full resolution, instead of smoothing them away as `SIGReg` does.
- **Expected gain:** `+0.02 to +0.05` on `min8` (`CD19`, `CD56`, `HLA-DR`) and `+0.03` on `bal_acc6` upon fine-tuning.
- **Cheapest falsifier (+ GPU-h):** 50-epoch Cross-Modality MAE on `b1` (`ConvNeXt-B` encoder + lightweight FPN decoder), followed by 10-epoch `b1to0` fine-tune vs. `N137-A` SSL checkpoint. **~7.0 GPU-h.** Falsified if fine-tuned `CD19`/`CD56`/`bal_acc6` fail to beat `N137-A`.
- **Build cost:** Medium (~250 LOC FPN decoder + cross-modality SSL loop).

### Idea 6 — Label-Free Bayes-Ceiling Audit + Neighbor-Bleed Context Conditioning (`48×48` Core vs. `128×128` Annulus) `[CHALLENGES UNTESTED `r = 0.80` ASSUMPTION]`
*Challenges the assumption that `CD19 = 0.376` is purely a model-capacity failure rather than partly an unmeasured fluorescence/neighbor-bleed ceiling or pure B-vs-T misclassification.*
- **Mechanism:**
  1. **0.1-GPU-h Diagnostic (before training):** On `b0`/`b1` `eval_preds` and `targets_v5cx_v10.npz`, decompose `CD19`, `CD56`, `CD123`, `HLA-DR` variance into **between-lineage ($R^2_{\text{oracle}}$)** vs. **within-negative / neighbor-proximity variance** (correlating `Y[CD19]` residuals with neighboring-cell intensity in the `128×128` crop and cell area).
  2. **Architectural Fix (if bleed/context exists, or for small-cell isolation):** Feed the shared encoder **dual-gated spatial crops** (`48×48` cell-core features + `128×128` context annulus features with an explicit center-distance positional channel $r/64$) so the decoder can regress out neighboring-cell fluorescence spillover and isolate cell-intrinsic markers.
- **Why it solves the root problem:** Quantifies whether `CD19 r >= 0.80` is bottlenecked by **B-vs-T classification precision** (solvable via Ideas 1–5) or by **fluorescence bleed / within-negative label noise** (only solvable by spatial context disentanglement or target-label denoising), preventing blind optimization against an impossible ceiling.
- **Expected gain:** Diagnostic removes blind spots immediately; if neighbor bleed / corner clutter accounts for `>0.03` `r`, core+context disentanglement adds `+0.02 to +0.05` on `CD19`/`CD123`.
- **Cheapest falsifier (+ GPU-h):** **0.1 GPU-h** (CPU script on existing `eval_preds` + `targets_v5cx_v10`) for the ceiling decomposition; **~2.5 GPU-h** (`1` `b1to0` seed with center-distance channel + core/annulus pooling) if bleed is significant.
- **Build cost:** Very low (~60 LOC diagnostic; ~80 LOC core+annulus pooling).

---

## Recommended Execution Order (Cheapest Falsifiers First)

| Order | Step | Target Bottleneck | Est. Cost |
|---|---|---|---|
| 1 | **Idea 6 diagnostic** (within-class vs. lineage ceiling + neighbor bleed on `CD19`/`CD123`/`HLA-DR`) | Identifies exact `min8` vs. `bal_acc6` bottleneck | **0.1 GPU-h** |
| 2 | **Idea 2** (24-GMM external marginal likelihood + logit-adjusted 6-lineage + non-linear prototype `reg`) | Directly solves **6-lineage classification** + `HLA-DR`/`CD19` conflict | **3.0 GPU-h** |
| 3 | **Idea 1** (steerable physics basis + stride-1/2 stem + 8-way $D_4$ + attention pooling) | Restores fine B/T/NK chromatin & NA-scattering signal | **3.5 GPU-h** |
| 4 | **Idea 4** (marker-stratified batch + FIFO queue `1 - r` + source-draw 1D-Wasserstein) | Fixes rare `CD19`/`CD123`/`CD56` minibatch starvation | **2.5 GPU-h** |
| 5 | **Idea 3** (`[z_shared, z_LF-only]` multi-donor split across S-BIAD452 + Cleanet + BSCCM) | Breaks 1-donor BSCCM confounding safely | **4.0 GPU-h** |
| 6 | **Idea 5** (Cross-Modality MAE replacing blurred `SIGReg` SSL) | Upgrades pretrained representations for fine texture | **7.0 GPU-h** |
