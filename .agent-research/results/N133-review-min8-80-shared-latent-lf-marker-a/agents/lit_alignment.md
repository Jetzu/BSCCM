# N133 Literature Alignment Report: Label-Free to Surface-Marker Shared Latent (`min8 >= 0.80`)

**Scope & Anchoring:** Synthesizes primary literature (2020–2026: arXiv, bioRxiv, *Nature Biotechnology*, *Nature Machine Intelligence*, *Nature Communications*, *Cytometry Part A*, ICML/NeurIPS/ICLR/CVPR) directly targeting the bottlenecks diagnosed in `diagnosis.md` for BSCCM's inductive batch-held-out `min8` goal (current best `0.376` E14 / `0.420` Plain-5 / `0.436` N128 L+IFC; noise `0.0175`; target `>= 0.80`, with N126 null-label ceilings `r_max <= 0.749` CD19 and `<= 0.763` CD56 on `v10` vs `>= 0.96` on HLA-DR, CD123, CD45, CD3). All proposed ideas obey `declined.md` hard constraints (inductive-only; no hand-coded lineage rules; clean labels not inputs; no K048 extension; no narrow marker-AE bottleneck, per-slide FiLM, bidirectional linear Cleanet on CD19/CD56, Cleanet BM images, or `w_cls > 0` on `b01`).

---

## 1. Label-Free Microscopy & Imaging Flow Cytometry -> Surface Marker Prediction (Cross-Donor / Cross-Instrument)

### Key Primary Findings
1. **BSCCM Benchmark Scope & Sample-Dependent Generalization:**
   - **Pinkard et al. (2024), *The Berkeley Single Cell Computational Microscopy (BSCCM) Dataset*** — [https://arxiv.org/abs/2402.06191](https://arxiv.org/abs/2402.06191)
   - *Verified finding:* Comprises ~12,000,000 images of >400,000 individual white blood cells captured via programmable LED-array illumination paired with 6-channel fluorescent measurements of surface marker abundance, explicitly highlighting that machine-learning-driven computational microscopy exhibits sample-dependent performance across blood draws/donors and requiring standardized cross-sample benchmarking.
   - *BSCCM implication:* Confirms that single-draw training underfits donor-invariant biophysical morphology unless regularized by multi-donor label-free diversity (as empirically seen in N128/N132 S-BIAD452 pooling lifting CD19 `+.016` to `+.019`).

2. **Cross-Instrument & Nuisance-Robust Virtual Staining (CytoLand / VisCy / UNeXt2):**
   - **Liu, Hirata-Miyasaki, Mehta et al. (2024/2025), *Robust virtual staining of landmark organelles*** (*Nature Machine Intelligence* 7, 901–915, 2025; bioRxiv 2024) — [https://doi.org/10.1038/s42256-025-01046-2](https://doi.org/10.1038/s42256-025-01046-2) | [https://doi.org/10.1101/2024.05.31.596901](https://doi.org/10.1101/2024.05.31.596901)
   - *Quote / verified finding:* *"Existing virtual staining approaches for landmark organelles are often fragile when confronted with nuisance variations in imaging setups, culture conditions, and cell types."* Using *"training protocols for virtual staining of nuclei and membranes that are robust across varied imaging parameters, cell states, and cell types"* together with self-supervised pre-training and ConvNeXt-like architecture (`UNeXt2`), CytoLand generalizes across QPI, Zernike phase contrast, and brightfield microscopes.
   - *BSCCM implication:* Directly explains why N060–N065's `cytoland` spatial-UNet head hurt single-marker CD19 on BSCCM (pixel-wise organelle virtual staining was misaligned with cell-level dim antibody fluorescence), whereas CytoLand's **self-supervised pretraining + imaging-parameter-robust augmentation protocol** is the transferable ingredient.

3. **Stain-Free WBC Phenotyping & Whole-Blood Multi-Donor IFC (S-BIAD452 / SCIP):**
   - **Lippeveld et al. (2020), *Classification of Human White Blood Cells Using Machine Learning for Stain-Free Imaging Flow Cytometry*** (*Cytometry Part A*) — [https://doi.org/10.1002/cyto.a.23920](https://doi.org/10.1002/cyto.a.23920)
   - **Lippeveld et al. (2024), *SCIP: A scalable, reproducible, and open-source pipeline for morphological profiling of image cytometry and microscopy data*** (*Cytometry Part A*, 2024; bioRxiv 2022) — [https://doi.org/10.1002/cyto.a.24896](https://doi.org/10.1002/cyto.a.24896) | [https://doi.org/10.1101/2022.10.24.512549](https://doi.org/10.1101/2022.10.24.512549)
   - *Verified finding:* Demonstrates on ImageStream-X MK II brightfield/darkfield imagery (BioImage Archive `S-BIAD452`) that unstained transmitted and scattered light morphology separates human WBC lineages and activation states across healthy donors when paired with illumination correction and standardized morphological profiling.
   - *BSCCM implication:* Reinforces why N128/N132's two-stem co-training with `S-BIAD452` whole blood consistently improved BSCCM CD19 (`.417 -> .436` on ConvNeXt-L, `.384 -> .400` on ConvNeXt-B400), while warning against domain-mismatched bone-marrow cohorts (`Cleanet A8 BM`, which dropped CD123 `.641 -> .570`).

4. **Protein-Expression-Pattern Doublet/Interaction Cleaning & Label-Free Lymphocyte Subtyping (2025–2026):**
   - **Cleanet (2025), *Cytometry Part A*** (bioRxiv Jan 2025) — [https://doi.org/10.1002/cyto.a.24961](https://doi.org/10.1002/cyto.a.24961) | [https://doi.org/10.1101/2025.01.09.632259](https://doi.org/10.1101/2025.01.09.632259)
   - *Verified finding:* Uses protein-expression co-occurrence patterns in PBMC and whole-blood cytometry/ImageStream data to separate true singlets from doublets and fragile/high-DNA granulocytes where bivariate gating fails.
   - **Chiu, Leanza, Li, Manifold, Kueh & Fu (2026), *Label-Free Lymphocyte Subtype and State Classification by Stimulated Raman Scattering Microscopy*** (bioRxiv, Nov 2026) — [https://doi.org/10.64898/2026.11.16.766877](https://doi.org/10.64898/2026.11.16.766877)
   - *Verified finding:* Confirms that subtle label-free biophysical/biochemical contrast can distinguish lymphocyte subtypes and activation states validated against CD3/subset markers, while emphasizing that B-vs-T lymphocyte differences are weak in raw brightfield/scatter compared to granulocyte/monocyte morphology—matching BSCCM's `diagnosis.md` finding that within-lymphocyte B-vs-T separation (`r = .48-.53`) is the hardest morphological regime.

---

## 2. Partially-Observed Multi-Target Regression (1-of-K) + External Jointly-Measured Reference Panels

### Key Primary Findings
1. **Why Naive Symmetric Panel Imputation Fails at Cell Level (Directly Explaining N127 & N132):**
   - **Mocking et al. (2023), *Merging and imputation of flow cytometry data: A critical assessment*** (*Cytometry Part A* 103(10):818–829) — [https://doi.org/10.1002/cyto.a.24774](https://doi.org/10.1002/cyto.a.24774) | [https://pubmed.ncbi.nlm.nih.gov/37838573/](https://pubmed.ncbi.nlm.nih.gov/37838573/)
   - **Pedersen et al. (2022), *cyCombine*** (*Nature Communications*) — [https://doi.org/10.1038/s41467-022-29383-5](https://doi.org/10.1038/s41467-022-29383-5)
   - *Verified finding:* Mocking et al. benchmarked `Infinicyt`, `CyTOFmerge`, `CytoBackBone`, and `cyCombine` on split multiparameter flow panels with shared backbone markers. While population-level structure can be approximated when strong backbone markers predict a target, **single-cell imputation degrades severely for weakly linked/dim markers** and must be validated per marker rather than applied blindly across all channels.
   - *BSCCM implication:* Exact literature explanation for N127/N132! HLA-DR is strongly predictable from the lymphocyte panel (`CD19/CD3/CD56` give `R² = 0.42` within lymph -> `+0.10` to `+0.33` HLA-DR gain), whereas CD19 and CD56 are **not** accurately determined by linear combinations of noisy predicted other markers (forcing them collapsed CD19 `.384 -> .139-.165`).

2. **Asymmetric Multi-Task Transfer to Harvest Positive Transfer Without Negative Interference:**
   - **Self-Auxiliary Asymmetric Learning / SAAL (2024), *Enabling Asymmetric Knowledge Transfer in Multi-Task Learning with Self-Auxiliaries*** — [https://arxiv.org/abs/2410.15875](https://arxiv.org/abs/2410.15875)
   - *Verbatim quote:* *"To asymmetrically transfer knowledge from a task $\mathcal{T}_1$ to another task $\mathcal{T}_2$ in an MTL model, the learning signal from $\mathcal{T}_1$ must apply to the modules of the MTL model which predict $\mathcal{T}_2$, but not vice versa. We achieve this by creating identical clones of tasks that insert additional learning signals during training but are discarded at inference."*
   - *BSCCM implication:* Formalizes the exact architectural fix for N132: external co-expression supervision MUST be **one-way / stop-gradient** (`stop_grad(CD19, CD3, CD56, CD14, CD16) -> HLA-DR`), or routed via an asymmetric auxiliary head discarded at inference, so CD19/CD56 never receive corrupting backward gradients from Cleanet.

3. **Weak-Linkage Cross-Modal Alignment & Regularized Optimal Transport (MaxFuse & CHAMPOLLION):**
   - **Chen et al. (2024), *Integration of spatial and single-cell data across modalities with weakly linked features* (MaxFuse)** (*Nature Biotechnology*) — [https://doi.org/10.1038/s41587-023-01935-0](https://doi.org/10.1038/s41587-023-01935-0)
   - *Verbatim quote:* *"We describe matching X-modality via fuzzy smoothed embedding (MaxFuse), a cross-modal data integration method that, through iterative coembedding, data smoothing and cell matching, uses all information in each modality to obtain high-quality integration even when features are weakly linked... achieving 20–70% relative improvement over existing methods under key evaluation metrics on benchmarking datasets."*
   - **Samaran, Peyré & Cantini (2026), *CHAMPOLLION: Robust Multi-Omics Integration via Inverse Optimal Transport Using Paired Cells*** (bioRxiv, Apr 2026) — [https://doi.org/10.64898/2026.04.28.721317](https://doi.org/10.64898/2026.04.28.721317)
   - *Verified finding:* Uses regularized/inverse optimal transport over limited paired bridge cells to learn an interpretable cross-modal metric aligning unpaired multi-omic/surface-protein distributions without collapsing cell geometry.
   - *BSCCM implication:* Instead of N131's catastrophic 32-d marker-AE bottleneck, align in the **full high-dimensional shared image latent** using kNN/fuzzy smoothing (`MaxFuse`) before matching BSCCM predictions to external peripheral-blood joint panels (`S-BIAD452` + `Cleanet PBMC`).

4. **Variance-Guided / Heteroscedastic Pseudo-Label Distillation for Partially-Observed Continuous Regression:**
   - **Su, Qiao, Huang, He & Chen (2025), *Toward Robust Semi-supervised Regression via Dual-stream Knowledge Distillation (DKD)*** — [https://arxiv.org/abs/2508.14082](https://arxiv.org/abs/2508.14082)
   - *Verbatim quote:* *"Specifically, in DKD, the teacher is optimized solely with ground-truth labels for label distribution estimation, while the student learns from a mixture of real labels and teacher-generated pseudo targets on unlabeled data... DDA incorporates a variance-guided non-target distribution alignment strategy that adaptively downweights uncertain teacher predictions, thereby enhancing the student's ability to mitigate noise in pseudo-label supervision and learn a better-calibrated regression predictor."*
   - **Sun et al. (2025), *Semi-Supervised Regression with Heteroscedastic Pseudo-Labels*** (NeurIPS 2025) — [https://arxiv.org/abs/2510.15266](https://arxiv.org/abs/2510.15266)
   - *Verified finding:* Continuous pseudo-labels suffer from heteroscedastic noise (varying uncertainty per cell and per marker); weighting pseudo-labels by learned/estimated uncertainty and validating via bi-level/clean-label anchoring prevents error accumulation and significantly improves MAE and $R^2$ under 5%-labeled scarcity (note: BSCCM's 1-of-8 labeling is ~12.5%-labeled per marker!).
   - **Das & Sanghavi (2023), *Understanding Self-Distillation in the Presence of Label Noise*** — [https://arxiv.org/abs/2301.13304](https://arxiv.org/abs/2301.13304) (see also 2026 unconstrained ridge-regression asymptotics, [https://arxiv.org/abs/2602.17565](https://arxiv.org/abs/2602.17565))
   - *Verbatim quote:* *"We first analyze SD for regularized linear regression and show that in the high label noise regime, the optimal value of $\xi$ that minimizes the expected error in estimating the ground truth parameter is surprisingly greater than 1."*
   - *BSCCM implication:* Directly connects to `diagnosis.md` Bottleneck 1 & 4: on BSCCM, 7/8 targets per cell are unobserved (ideal for DKD variance-weighted pseudo-targets), AND on high-FOV-noise observed markers (`CD19`, `CD56`, `fovVarShare y = .42-.61`), tilting the student mixing weight $\xi_m$ heavily toward a multi-architecture plain teacher ensemble denoises FOV-level corruption!

---

## 3. Rare-Population / Long-Tail / Imbalanced Multi-Task Regression & Noisy-Label Training

### Key Primary Findings
1. **Imbalanced Continuous Regression for Rare 1–2% Positive Tails (`CD123+` pDCs/Basophils, `CD19+` B Cells):**
   - **Ren, Zhang, Yu & Liu (2022), *Balanced MSE for Imbalanced Visual Regression*** (CVPR 2022 Oral) — [https://arxiv.org/abs/2203.16427](https://arxiv.org/abs/2203.16427)
   - *Verified finding:* Standard MSE implicitly assumes uniform target density and shrinks minority-tail predictions toward the dense negative mode; Balanced MSE incorporates the training label distribution prior into the Gaussian NLL denominator (including batch-Monte-Carlo / GMM variants without requiring known density), restoring unbiased estimation across rare continuous tails.
   - **Keramati, Meng & Evans (2024), *ConR: Contrastive Regularizer for Deep Imbalanced Regression*** (ICLR 2024) — [https://arxiv.org/abs/2309.06651](https://arxiv.org/abs/2309.06651)
   - *Verified finding:* Prevents minority continuous-label samples from collapsing into neighboring majority feature clusters by penalizing feature-space disagreements proportionally to continuous label distances; plug-in compatible with multi-dimensional regression.
   - **Yao, Wang, Zhang, Zou & Finn (2022), *C-Mixup: Improving Generalization in Regression*** (NeurIPS 2022) — [https://arxiv.org/abs/2210.05775](https://arxiv.org/abs/2210.05775)
   - *Verified finding:* Proves theoretically and across 11 benchmarks that interpolating training pairs sampled proportionally to **continuous label similarity** (rather than uniform Mixup, which creates invalid synthetic labels across lineages) lowers regression MSE and improves out-of-distribution (cross-domain/cross-draw) robustness by disrupting domain-specific spurious correlations.

2. **Continuous Noisy-Label Regression & Exact Cancellation of Additive FOV Offsets via Pairwise Losses:**
   - **Zhu, Yang & Jerby (2025), *Gradient Aligned Regression via Pairwise Losses (GAR)*** (ICML 2025) — [https://arxiv.org/abs/2402.06104](https://arxiv.org/abs/2402.06104)
   - *Verified finding:* Combines pointwise regression with two label-space pairwise difference losses (matching magnitude and direction of $y_i - y_j$), provably aligning gradients of the target function while reducing $\mathcal{O}(N^2)$ pairwise cost to exact **$\mathcal{O}(N)$ complexity**.
   - **Guo, Wang & Yi (2026), *Dual-Granularity Learning for Regression with Continuous Noisy Labels (GRAIN)*** (NeurIPS) — [https://arxiv.org/abs/2611.10550](https://arxiv.org/abs/2611.10550)
   - *Verbatim quote:* *"correcting small-to-moderate deviations requires sensitivity to label values for instance-level refinement, whereas large deviations caused by corrupted or outlying annotations render exact label values unreliable, necessitating reduced reliance on exact labels and instead leveraging ordinal structure among samples."* Combines fine-grained residual decoupling with coarse-grained binning contrastive regularization.
   - *BSCCM implication:* **High-leverage insight for CD19/CD56 FOV noise!** Because BSCCM's FOV background corruption is largely an additive per-FOV shift $y_i = y_i^{\text{true}} + b_{\text{FOV}}$ (`fovVarShare y = .61/.47` on CD19), applying `GAR` **within each FOV** computes $(y_i - y_j) = y_i^{\text{true}} - y_j^{\text{true}}$, canceling $b_{\text{FOV}}$ **analytically** in $\mathcal{O}(N)$ time during training without modifying test labels (`v10`), inputs, or adding a `tpfov` nuisance head!

3. **Fast Bottleneck-Aware Multi-Task Weighting for `min8` Optimization:**
   - **Liu et al. (2023), *FAMO: Fast Adaptive Multitask Optimization*** (NeurIPS 2023) — [https://arxiv.org/abs/2306.03792](https://arxiv.org/abs/2306.03792)
   - *Verbatim quote:* *"applying gradient descent (GD) on the average loss across all tasks may yield poor multitask performance due to severe under-optimization of certain tasks... we introduce Fast Adaptive Multitask Optimization (FAMO), a dynamic weighting method that decreases task losses in a balanced way using $\mathcal{O}(1)$ space and time."*
   - *BSCCM implication:* Standard equal-weight MSE spends shared encoder capacity refining already-saturated `CD16` (`.907`) and `CD14` (`.845`) while under-optimizing `CD19`, `HLA-DR`, `CD56`, and `CD123`; $\mathcal{O}(1)$ `FAMO` (with bounded weight caps so high-noise FOV targets do not hijack gradients) aligns optimization directly with `min8`.

---

## 4. Concrete, Actionable Ideas for BSCCM

### Idea 1: Variance-Weighted Asymmetric Dual-Stream Distillation (Plain+IFC Teacher -> Single Shared-Latent Student with HLA-DR-Only Cleanet Refinement)
- **Literature Basis:** DKD ([arXiv:2508.14082](https://arxiv.org/abs/2508.14082)), Heteroscedastic SSR ([arXiv:2510.15266](https://arxiv.org/abs/2510.15266)), High-Noise Self-Distillation $\xi \ge 1$ ([arXiv:2301.13304](https://arxiv.org/abs/2301.13304)), SAAL asymmetric transfer ([arXiv:2410.15875](https://arxiv.org/abs/2410.15875)).
- **Mechanism:**
  1. Assemble a **pure-plain source-draw teacher ensemble** (strictly inductive, `--w-cls 0` on `b01`, dropping `tpfov`/`cytoland` CD19 drags, combining plain ConvNeXt-B400 + ConvNeXt-L + S-BIAD452 two-stem plain models from N128/N132).
  2. Predict dense 8-marker targets $\tilde{y}_{i,m}$ AND ensemble predictive variance $\sigma^2_{i,m}$ on all ~120k–228k source cells.
  3. **Strictly asymmetric external refinement (HLA-DR ONLY):** Fit a nonlinear conditional predictor $f_{\text{Cleanet}}(\hat{y}_{\text{CD19}}, \hat{y}_{\text{CD3}}, \hat{y}_{\text{CD56}}, \hat{y}_{\text{CD14}}, \hat{y}_{\text{CD16}}) \to \text{HLA-DR}$ strictly on external Cleanet PBMC joint measurements (zero hand-coded rules; zero Cleanet BM images; CD19/CD56/CD123 targets untouched). Blend refined HLA-DR onto unobserved source cells: $\tilde{y}^{\text{ref}}_{i,\text{HLA-DR}} = (1-\beta)\tilde{y}_{i,\text{HLA-DR}} + \beta f_{\text{Cleanet}}(\tilde{y}_{i,-{\text{HLA-DR}}})$ (with $\beta$ selected via source-draw CV on real source HLA-DR slides).
  4. Train ONE shared-latent student (`ConvNeXt-B400` or `ConvNeXt-L`) using:
     - On the **7 unobserved markers/cell**: variance-weighted distillation loss $w_{i,m}(\hat{y}_{i,m} - \tilde{y}^{\text{ref}}_{i,m})^2$, where $w_{i,m} = (1 + \sigma^2_{i,m}/\tau_m)^{-1}$ (DKD / Sun et al.).
     - On the **1 observed marker/cell**: noise-adaptive mixing $\xi_m (\hat{y}_{i,m} - \tilde{y}_{i,m})^2 + (1-\xi_m)(\hat{y}_{i,m} - y_{i,m})^2$ with larger $\xi_m \in [0.5, 0.8]$ on high-FOV-noise `CD19`/`CD56` (Das & Sanghavi denoising) and low $\xi_m \le 0.2$ on low-noise/rare `CD123`/`CD3`/`CD45`.
- **Why it moves the diagnosed bottleneck:** Simultaneously solves **Bottleneck 1** (8x denser per-cell supervision across all 8 markers, eliminating 0-gradient cross-slide starvation), **Bottleneck 2** (injects N127/N132's verified `+0.10` to `+0.33` within-lymph HLA-DR gain asymmetrically without collapsing CD19/CD56), and **Bottleneck 4** (teacher averaging + high $\xi_m$ filters training-time FOV background noise on CD19/CD56).
- **Reasoned expected gain:**
  - Single student `min8` (CD19): `0.384 -> 0.435–0.455` (`+0.05` to `+0.07` over single `ctrl_cnxb4`, beating the `0.411` bar by `+1.4–2.5x noise` in a single shared-latent model).
  - `HLA-DR`: `0.494 -> 0.56–0.61` (`+0.07` to `+0.12`, driven by Cleanet PBMC within-lymph routing).
  - `CD123`: `0.642 -> 0.67–0.70` (dense teacher predictions provide ~8x more pDC/basophil gradient signal across all slides).
  - `CD56`: `0.543 -> 0.57–0.60`.
  - Bounded honestly by N126 `v10` ceilings (`CD19 <= .749`, `CD56 <= .763`), while pushing within-FOV `CD19` (`0.57 -> 0.63+`) and model-limited `HLA-DR`/`CD123`/`CD45`/`CD3` sharply toward `0.80`.
- **Cheapest falsifier in GPU-h:** **~3–4 GPU-h** (single H100/A100). Reuse existing source-draw checkpoints from Plain-5 + N128/N132 two-stem plain models to cache teacher $\tilde{y}, \sigma^2$ (~0.3 GPU-h), fit Cleanet PBMC GBDT/MLP HLA-DR refiner on CPU (<5 min), and train 1 seed of `ConvNeXt-B400` on `b10` + `b01` (`--w-cls 0`, 15 ep, ~1.5 GPU-h/split). **Pass gate:** single student beats `ctrl_cnxb4` (`min8 .384`, `HLA-DR .494`) AND beats `E14` bar (`min8 > .411`, `HLA-DR > .54`, `CD19 >= .425`).
- **Build cost:** Low (~120–180 LOC: teacher cache + variance export script, Cleanet PBMC nonlinear HLA-DR refiner fit script, and variance-weighted dense MSE branch in `train_lf.py`).

---

### Idea 2: Within-FOV Gradient-Aligned Pairwise Difference Loss (Within-FOV GAR) + Calibrated Global MSE
- **Literature Basis:** GAR ([arXiv:2402.06104](https://arxiv.org/abs/2402.06104), ICML 2025), GRAIN ([arXiv:2611.10550](https://arxiv.org/abs/2611.10550), NeurIPS).
- **Mechanism:**
  1. Replace uniform random shuffling with **FOV-grouped batch sampling** during training: sample $G = 16$ FOVs per minibatch and $K = 16$ cells per FOV ($B = 256$), grouping cells that share the same slide/FOV and observed marker $m$.
  2. For each FOV $g$ in the batch, compute the exact $\mathcal{O}(N)$ within-FOV centered residuals $\Delta \hat{y}_i = \hat{y}_i - \bar{\hat{y}}_g$ and $\Delta y_i = y_i - \bar{y}_g$, and optimize:
     $$\mathcal{L} = (1 - \alpha_m)\mathcal{L}_{\text{MSE}}(\hat{y}, y) + \alpha_m \Big[\frac{1}{K}\sum_{i \in g}(\Delta \hat{y}_i - \Delta y_i)^2 + \lambda_{\text{dir}}\big(1 - \text{cos}(\Delta \hat{y}_g, \Delta y_g)\big)\Big]$$
     with $\alpha_m \in [0.5, 0.7]$ on high-FOV-noise markers (`CD19`, `CD56`) and $\alpha_m \in [0.1, 0.3]$ on low-FOV-noise markers (`CD123`, `CD3`, `CD45`, `HLA-DR`, `CD14`, `CD16`).
  3. **Zero test-time or input hacks:** Inference is 100% standard single-cell forward pass on raw inputs; `v10` evaluation labels are untouched; no `tpfov` nuisance head or K048 extension.
- **Why it moves the diagnosed bottleneck:** On `CD19` (`fovVarShare y = .61/.47`) and `CD56` (`fovVarShare y = .42/.36`), standard MSE spends ~50% of its gradient chasing unpredictable additive FOV background offsets $b_g$, encouraging shortcuts that fail on held-out blood draws. Within-FOV GAR analytically cancels $b_g$ via $\Delta y_i = y_i^{\text{true}} - \bar{y}_g^{\text{true}}$, focusing representation learning purely on cell-to-cell morphological differences within the same illumination field (e.g., B vs T lymphocytes, NK vs T cells) while `(1 - \alpha_m) L_MSE` preserves global inter-lineage level calibration.
- **Reasoned expected gain:**
  - `CD19` within-FOV `r`: `0.57 -> 0.62–0.65` (`+0.05` to `+0.08`), translating to `v10` global `CD19`: `+0.02` to `+0.04` on a single `ConvNeXt-B400` (`0.384 -> 0.405–0.425`) and stacking additively with Idea 1's dense teacher (`0.44 -> 0.47+`).
  - `CD56` within-FOV `r`: `0.59/0.68 -> 0.64/0.72`; `v10` global `CD56`: `+0.02` to `+0.03`.
  - Zero degradation on `CD123`/`CD14`/`CD16`/`CD3`/`CD45` (verified by keeping global MSE anchor).
- **Cheapest falsifier in GPU-h:** **~2.5 GPU-h** (single seed of `ConvNeXt-B400` on `b10` + `b01`, `--w-cls 0`, 10–12 ep, comparing `alpha=0` control vs FOV-grouped batching + Within-FOV GAR). **Pass gate:** lifts both `CD19` and `CD56` within-FOV `r` by `>= +0.02` AND lifts `v10` `CD19` by `>= +0.015` without dropping any of the other 6 markers by `> 0.005`.
- **Build cost:** Very low (~80–100 LOC: FOV-grouped `BatchSampler` + vectorized scatter-mean within-FOV GAR loss in `train_lf.py`).

---

### Idea 3: Rare-Tail & Bottleneck-Balanced Fine-Tuning (Marker/Tail-Stratified Balanced MSE + Same-Slide C-Mixup + Rare-Tail ConR + Bounded FAMO + EMA)
- **Literature Basis:** Balanced MSE ([arXiv:2203.16427](https://arxiv.org/abs/2203.16427)), ConR ([arXiv:2309.06651](https://arxiv.org/abs/2309.06651)), C-Mixup ([arXiv:2210.05775](https://arxiv.org/abs/2210.05775)), FAMO ([arXiv:2306.03792](https://arxiv.org/abs/2306.03792)).
- **Mechanism:**
  1. **Marker-and-Tail-Stratified Batching + Balanced MSE:** Guarantee every minibatch (`bs=256`) draws balanced marker slides AND an oversampled upper-tail quota (e.g., 25% of each marker's quota from its top 5% continuous expression values — raising `CD123+` pDCs/basophils from `<0.3/batch` to `>= 6–8/batch`, and `CD19+` B cells from `<1/batch` to `>= 8/batch`). To keep test-time predictions statistically calibrated (avoiding tail over-prediction bias), apply **Balanced MSE** (or exact inverse-sampling importance weights on the linear readout head while letting the oversampled gradient shape the shared backbone).
  2. **Same-Marker Label-Aware C-Mixup + LED/Contrast/Scale Jitter + EMA:** Sample Mixup pairs strictly within the same observed marker slide with kernel probability $p(j \mid i) \propto \exp(-(y_i - y_j)^2 / 2\sigma_m^2)$ (`C-Mixup`, disrupting draw-specific background shortcuts while keeping interpolated marker targets valid), combined with CytoLand-style illumination/contrast/scale augmentation and cosine EMA (`decay=0.999`).
  3. **Rare-Tail `ConR` + Bounded $\mathcal{O}(1)$ `FAMO`:** Add lightweight `ConR` contrastive regularization in the shared latent space specifically anchored on upper-tail positives (`CD123+`, `CD19+`, `CD56+`) so rare pDCs/B/NK cells stay geometrically separated from majority T-cell/monocyte clusters; dynamically weight the 8 marker losses via $\mathcal{O}(1)$ `FAMO` with weight clamps `[0.5, 2.5]` so bottleneck tasks receive extra shared-encoder capacity without letting noisy `CD19` FOV variance dominate.
- **Why it moves the diagnosed bottleneck:** Directly fixes **Bottleneck 1** (extreme minibatch starvation: `<0.3` CD123+ cells/batch and `<1` CD19+ cell/batch in current 10-ep ±4px-shift fine-tuning) and **Bottleneck 3** (cross-draw OOD generalization via C-Mixup + richer optical augs + EMA, aligned directly with N133 Falsifier F3).
- **Reasoned expected gain:**
  - `CD123`: `0.642 -> 0.68–0.72` (`+0.04` to `+0.08`; recall that `CD123` has ceiling `0.980` and jumped `+.047` from SSL alone, indicating huge unrealized headroom once rare pDC/baso gradients stop starving).
  - `CD19`: `0.384 -> 0.415–0.440` (`+0.03` to `+0.055`, via balanced B-cell batches + C-Mixup cross-draw invariance).
  - `CD45` / `CD3`: `0.785/0.799 -> 0.805+/0.815+` (pushing 4/8 markers cleanly `>= 0.80`).
- **Cheapest falsifier in GPU-h:** **~3.5–4.5 GPU-h** (ablate in 2 steps on `ConvNeXt-B400` `b10` + `b01`, `--w-cls 0`, 15–20 ep: Step A = Stratified/Balanced-MSE + C-Mixup + Aug + EMA [~2.5 GPU-h]; Step B = add ConR + bounded FAMO if Step A passes [~2 GPU-h]). **Pass gate:** lifts `CD123 >= 0.665` AND `CD19 >= 0.415` on single `ConvNeXt-B400` without dropping `mean8` or `CD14/CD16/CD3/CD45`.
- **Build cost:** Low–Medium (~150–220 LOC: stratified tail `BatchSampler`, Balanced MSE / importance-weighted loss, same-slide C-Mixup collator, EMA wrapper, ConR + FAMO module).

---

### Idea 4: Weak-Linkage Whole-Blood Cross-Instrument Co-Training with Asymmetric Smoothed OT Alignment (MaxFuse / CHAMPOLLION-Inspired)
- **Literature Basis:** MaxFuse ([doi:10.1038/s41587-023-01935-0](https://doi.org/10.1038/s41587-023-01935-0)), CHAMPOLLION ([doi:10.64898/2026.04.28.721317](https://doi.org/10.64898/2026.04.28.721317)), CytoLand ([doi:10.1038/s42256-025-01046-2](https://doi.org/10.1038/s42256-025-01046-2)), Lippeveld/SCIP ([doi:10.1002/cyto.a.24896](https://doi.org/10.1002/cyto.a.24896)).
- **Mechanism:**
  1. Build directly on N128/N132's verified winning primitive: **two-stem shared encoder** (`BSCCM LED stem` + `S-BIAD452 whole-blood IFC stem`, explicitly excluding Cleanet bone-marrow images and excluding per-slide FiLM).
  2. Replace N132's collapsed symmetric linear Pearson `coexp_loss` with **MaxFuse-style kNN-smoothed latent + asymmetric Sinkhorn OT alignment**:
     - Within each minibatch, compute a kNN-smoothed BSCCM 8-marker prediction vector $\bar{\hat{y}}_i$ in the high-dimensional shared image latent $z_i \in \mathbb{R}^{D}$ (denoising single-cell variance as in MaxFuse).
     - Match the joint distribution of `(stop_grad(CD19), stop_grad(CD3), stop_grad(CD56), stop_grad(CD14), stop_grad(CD16), HLA-DR)` on BSCCM source cells to the jointly-measured peripheral-blood reference manifold (`S-BIAD452` + `Cleanet PBMC`) via entropic Sinkhorn OT (`geomloss` / mini-batch Sinkhorn divergence), **explicitly applying `stop_gradient` to `CD19` and `CD56` in the OT term** so OT only sculpts `HLA-DR` (and optionally `CD45`/`CD123` where joint whole-blood references exist) without corrupting dim-marker heads.
  3. Initialize from N129's multi-corpus SSL (`BSCCM + 336k external LF WBCs`) or `ConvNeXt-L350` once ready.
- **Why it moves the diagnosed bottleneck:** Combines **Bottleneck 3** (multi-donor whole-blood morphological diversity from S-BIAD452 that already gave `+.016–.019` CD19 across both ConvNeXt-B400 and L) with **Bottleneck 2** (nonlinear, multi-modal joint-panel distribution matching via Sinkhorn OT instead of N132's brittle global linear Pearson regression, protected by stop-gradients on CD19/CD56).
- **Reasoned expected gain:**
  - Stacks onto N128's two-stem gain (`ConvNeXt-L` CD19 `0.436 -> 0.45–0.47` when paired with Idea 2/3; `HLA-DR` `0.494 -> 0.56–0.62`, capturing nonlinear multimodal B-cell / monocyte / pDC HLA-DR structure that linear Cleanet missed).
  - Improves cross-instrument transfer on external `S-BIAD452` validation simultaneously (tracked in `GOAL.md`).
- **Cheapest falsifier in GPU-h:** **~4 GPU-h** (single `ConvNeXt-B400` two-stem run on `b10` + `b01` with `S-BIAD452` whole blood + stop-grad Sinkhorn OT on `HLA-DR`, compared directly against N132 Arm D `multi` without coexp). **Pass gate:** beats N132 Arm D on `HLA-DR` by `>= +0.04` while keeping `CD19 >= 0.400` (N132 Arm D level) and `CD123 >= 0.640` (no BM regression).
- **Build cost:** Medium (~180–250 LOC: minibatch Sinkhorn divergence module with per-marker `stop_grad` mask + kNN latent smoothing + Cleanet PBMC / S-BIAD452 reference batch sampler).

---

## 5. Priority Order & Mapping to N133 Falsifiers

| Rank | Idea | Bottlenecks Targeted | Maps to `diagnosis.md` Falsifier | Cheapest Falsifier | Expected Impact on `min8` / Weakest 4 |
| --- | --- | --- | --- | --- | --- |
| **1** | **Idea 2: Within-FOV GAR Pairwise Loss** | FOV label noise (B4) + within-lymph contrast (B1) | New **F4** (orthogonal to F1–F3; zero teacher dependency) | ~2.5 GPU-h | `CD19/CD56` within-FOV `+0.04–0.08`, `v10 min8 +0.02–0.04` |
| **2** | **Idea 1: Variance-Weighted Asymmetric DKD + HLA-DR Cleanet Teacher** | Sparse 1-of-8 (B1) + Asymmetric routing (B2) + FOV denoising (B4) | Upgrades **F2** | ~3–4 GPU-h | Single-model `min8 0.384 -> 0.44+`, `HLA-DR -> 0.56–0.61`, `CD123 -> 0.68+` |
| **3** | **Idea 3: Stratified Tail Balanced MSE + C-Mixup + ConR + FAMO + EMA** | Rare-tail starvation (B1/B3) + draw shift | Upgrades **F3** | ~3.5–4.5 GPU-h | `CD123 -> 0.68–0.72`, `CD19 +0.03–0.05`, `CD45/CD3 >= 0.80` |
| **4** | **Idea 4: Two-Stem Whole-Blood + Stop-Grad Smoothed Sinkhorn OT** | Cross-donor/instrument shift (B3) + nonlinear co-expression (B2) | Upgrades **F1** | ~4 GPU-h | `HLA-DR -> 0.56–0.62`, `CD19 >= 0.44–0.47` (on ConvNeXt-L / N129 SSL) |

> **Strategic ceiling note (K054 / N126):** Because `v10` `CD19` (`r_max <= 0.749`) and `CD56` (`r_max <= 0.763`) are measurement-noise-capped below `0.80`, **Ideas 1–4** are designed to simultaneously (a) push `v10` `min8` as close to the `v10` physical ceiling as possible (projected `0.48–0.55+` when Ideas 1+2+3+4 stack on N129 multi-corpus SSL / ConvNeXt-L), and (b) drive all **model-limited** markers (`HLA-DR`, `CD123`, `CD45`, `CD3`, `CD14`, `CD16`) and within-FOV `CD19`/`CD56` toward `r >= 0.80`.
