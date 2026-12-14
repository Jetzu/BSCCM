# N152 Outsider Solver Report

> **Provenance note:** **same-family outsider (Codex CLI unavailable)**. Generated in strict isolation reading only `GOAL.md`, `attempts.md`, and `declined.md`. All proposals obey hard constraints: NO virtual staining, strictly inductive (held-out draws `b1to0`/`b0to1` and held-out external donors never used in training or SSL), zero fluorescence inputs at test time, clean `targets_v5cx_v10.npz` evaluation truth, no hand-coded biological rules (only learned priors from Cleanet/S-BIAD452), and no `K048` test-slide background calibration.

---

## 0. First-Principles Diagnosis of the Stall (`min8 = 0.4383`, 6-lineage `~67.5%`)

Viewing BSCCM purely as a physics + statistical learning problem reveals **four structural mismatches** in the current pipeline:

1. **Single-slide partial observation + rare-positive tail drowning under MSE:** In BSCCM, each marker is measured on a separate slide per draw (`K058`), and bottlenecks like `CD19` (B cells, ~5–10% of PBMCs) and `CD123` (pDCs, ~1–2%) sit inside a huge non-specific fluorescence noise floor on 90–98% of cells. Pointwise MSE/correlation over raw noisy slide targets wastes gradients fitting autofluorescence noise on negative cells and leaves 7 of 8 marker heads completely unsupervised on every BSCCM cell—ignoring the strong joint marker manifold measurable in Cleanet A8 and S-BIAD452.
2. **Optical representation mismatch (24-ch LED stack vs RGB ViTs vs ConvNeXt):** Label-free discrimination of B cells (`CD19`), NK cells (`CD56`), and pDCs (`CD123`) lives in **directional phase gradients (DPC)**, **angular darkfield scattering**, and **radial nuclear-to-cytoplasmic (N/C) + granule geometry**. Global average pooling blurs N/C ratio, while feeding 24 unaligned LEDs through a low-LR RGB stem starves optical filters (`N151`) and blind LED dropout without conditioning collapses `CD123` (`K075`).
3. **Global-linear readout mismatch for multimodal markers:** `HLA-DR` (high on both B cells and monocytes/pDCs) and `CD56`/`CD16` (shared across distinct leukocyte geometries) are multimodal across the 6 lineages. Unconstrained global linear/MLP heads fight multimodal expression instead of tying continuous markers to phenotypic sub-clusters.
4. **Uncalibrated naive averaging of heterogeneous families:** `ConvNeXt` seeds have `0.958–0.975` residual correlation (`N148`), while `SuperBloom-L`/`DINOv3` break correlation (`0.893–0.907`, `N150`). Averaging raw uncalibrated predictions across `reg` and `lin` heads lets variance-mismatched models distort Pearson $r$.

---

## 1. Seven Concrete First-Principles Ideas

### Idea 1 — Noise-Floor-Gated Soft-Rank & Asymmetric Positive-Tail Loss *(Contradicts raw MSE/pointwise regression on noisy BSCCM slide labels)*
- **Mechanism:** Replace pointwise MSE on single-slide BSCCM targets with a two-term training objective computed per training slide/mini-batch:
  1. **Noise-gated pairwise margin ranking:** Estimate the negative-mode scale $(\mu_{\text{neg}, s}, \sigma_{\text{neg}, s})$ strictly from each *training* slide's label distribution (via median / lower-half MAD). Apply a differentiable logistic/soft-rank margin loss only on within-slide pairs $(i, j)$ where $|y_i - y_j| > \tau \sigma_{\text{neg}, s}$ (filtering out pure autofluorescence noise pairs).
  2. **Positive-tail weighted Pearson/Cosine loss:** Weight cell residuals by $w_i = 1 + \alpha \cdot \sigma\big((y_i - \mu_{\text{neg}, s} - 2\sigma_{\text{neg}, s}) / \sigma_{\text{neg}, s}\big)$ inside a batch-level Pearson loss so rare positive tails (`CD19+`, `CD123+`, `CD56+`) dominate gradient magnitude.
- **Why it works from first principles:** Pearson $r = \text{Cov}(y, \hat{y}) / (\sigma_y \sigma_{\hat{y}})$ is dominated by the squared leverage of rare high-expression cells, whereas MSE spends ~90% of gradient energy regressing noise fluctuations inside the negative fluorescence cluster, shrinking positive predictions toward the population mean. Within-slide pairwise ranking is invariant to monotonic slide-level staining gain/offset shifts without introducing per-slide delta heads (avoiding `K058` collapse).
- **Expected gain:** `+0.025 to +0.05` on `min8` (`CD19`, `CD123`, `CD56`); `+0.015 to +0.03` on rare-lineage `macro_prauc`.
- **Cheapest falsifier (GPU-h):** `2–3 GPU-h` (1x H100; 1 seed on `b1to0` + `b0to1` swapping only the regression loss in an existing `ConvNeXt-B` or `SuperBloom-L` run).
- **Build cost:** Low (~60–80 lines in loss function; zero architectural or data changes).

---

### Idea 2 — Physics-Aligned 3-Ch Basis + High-LR Equivariant 24-Ch Optical Adapter for ViTs *(Contradicts uniform low-LR RGB adaptation of 24-ch stacks into ViTs)*
- **Mechanism:** Split how 24-ch LED images enter `SuperBloom-L` / `DinoBloom-L` / `DINOv3`:
  1. **Frozen/low-LR RGB path:** Compute a deterministic 3-ch optical projection `[Brightfield_sum, Isotropic_Darkfield_sum, DPC_magnitude]` (normalized to hematology RGB luminance/contrast) so all 304M pretrained ViT filters fire immediately at low backbone LR.
  2. **Parallel high-LR (`10x–20x` LR) 24-ch Optical-Geometry Adapter:** Feed directional DPC axes ($\text{DPC}_{0^\circ, 45^\circ, 90^\circ, 135^\circ}$) + radial darkfield rings into a lightweight Conv stem + Zero-Conv / optical-token cross-attention injected into ViT blocks 1–4. Train with **LED-angle-coupled $D_4$ equivariant augmentation** (rotating/flipping the spatial image *simultaneously* permutes the 24 LED indices according to the physical LED array geometry).
- **Why it works from first principles:** Pretrained hematology ViTs expect color/luminance contrasts, not 24 unaligned LED angles; training a 24->3 stem at the same tiny LR as a 304M ViT leaves angular scattering under-fitted (`N151`), while naive 3-ch collapse destroys directional phase gradients and Mie darkfield scattering needed for B-cell vs T/NK separation. Decoupling the high-LR angular adapter preserves pretrained ViT semantics while capturing real optical phase/scattering physics, and LED-coupled $D_4$ augmentation enforces true physical $SO(2)$ rotation symmetry rather than breaking LED orientation.
- **Expected gain:** `+0.03 to +0.05` on standalone ViT `min8` (`0.4127 -> 0.445–0.465`); `+0.02` on 6-lineage balanced accuracy.
- **Cheapest falsifier (GPU-h):** `4–6 GPU-h` (`SuperBloom-L` on `b1to0` + `b0to1`, comparing uniform-LR stem vs 3-ch basis + high-LR Zero-Conv 24-ch adapter).
- **Build cost:** Medium (~150–200 lines: optical basis projection, LED-index $D_4$ permutation table, gated injection into early ViT blocks).

---

### Idea 3 — External Joint-Marker Prior Imputation for Missing BSCCM Slides *(Contradicts independent 8-marker heads and flat multi-dataset pretrain + short BSCCM Stage-2)*
- **Mechanism:** Exploit Cleanet A8 and S-BIAD452 (jointly measured 8-marker panels, training donors only) as a **learned joint-expression manifold prior** rather than just extra raw training rows:
  1. **Stage A (Joint-Marker Factor Prior):** Train a lightweight Conditional Masked-Marker Denoiser / Gaussian-Mixture Prior $P_\psi(y_{1..8}, c_{1..6})$ on Cleanet + S-BIAD452 train splits (mapping any observed marker subset + morphology latent to the posterior mean & covariance over all 8 markers and 6 lineages).
  2. **Stage B (Self-Consistent Imputed BSCCM Training):** On BSCCM training cells—where only 1 slide marker $m_i$ is observed and 7 are missing—infer soft pseudo-targets $\tilde{y}_{i, -m_i} = \mathbb{E}_{P_\psi}[y_{-m_i} \mid y_{i, m_i}, z_i]$ (with confidence weighted by $P_\psi$'s posterior precision) and train the LF encoder `LF -> z -> (8 markers, 6 lineages)` against both the observed slide label and the prior-imputed missing markers. At test time, decode strictly from LF latent $z$ (zero fluorescence inputs, zero hand-coded rules).
- **Why it works from first principles:** On BSCCM alone, a `CD19` slide cell has no `HLA-DR`/`CD3`/`CD14`/`CD45` labels, and `CD3`/`CD14`/`CD16` slides have no `CD19` label—so independent heads train `CD19` on ~1/8th of the cells with severe assay noise. Yet the 8 markers are strongly coupled on the biological simplex (`CD19+` cells co-express `HLA-DR`/`CD45` and lack `CD3`/`CD14`/`CD16`/`CD56`). Using a *learned* external joint prior (`Cleanet + S-BIAD452`, explicitly allowed by user ruling) transfers cross-marker mutual information from high-SNR markers (`CD14`, `CD16`, `CD3`) into the `CD19`/`HLA-DR`/`CD56` subspace of the shared latent.
- **Expected gain:** `+0.04 to +0.08` on `min8` (`CD19`, `HLA-DR`, `CD56`); `+0.02 to +0.04` on `macro_prauc` / 6-lineage classification.
- **Cheapest falsifier (GPU-h):** `3–4 GPU-h` (fit `P_psi` on Cleanet+S-BIAD452 train splits in <10 min; fine-tune existing `ConvNeXt` + `SuperBloom-L` on `b1to0` + `b0to1` with vs without imputed missing-marker consistency loss).
- **Build cost:** Medium (~180–220 lines: masked-marker denoiser on Cleanet/S-BIAD452 + confidence-weighted consistency loss).

---

### Idea 4 — Train-Draw Cross-Fitted Rank-Gaussian Stacking Across Orthogonal Families *(Contradicts naive equal-weight averaging of raw outputs)*
- **Mechanism:** Replace unweighted averaging of raw predictions across `ConvNeXt-24ch`, `SuperBloom-L`, `DINOv3`/`Cytoland`, `reg` heads, and `lin` 6-class probabilities:
  1. Using 5-fold stratified CV **strictly inside the training draw** (+ Cleanet/S-BIAD452 train splits), compute out-of-fold predictions for all model families and both head types (`reg` 8-dim + `lin` 6-dim logits/probs).
  2. Fit per-source, per-column **quantile / rank-Gaussian monotonic transforms** on the training draw so `reg` tails and `lin` posteriors live on matched normal-score scales.
  3. Fit a regularized **multi-output Ridge / low-rank linear meta-head** mapping all aligned family outputs `(families × [8 reg + 6 lin])` jointly to each marker $m$ (shrunk toward family-diverse weights, or equivalently trained as a compact gated fusion layer over frozen `[z_CNX, z_SBL, z_DINO] -> z_shared -> heads`). Apply frozen transforms + meta-weights at test time.
- **Why it works from first principles:** Minimum-variance linear combination under Pearson $r$ requires inverse-covariance weighting $\Sigma_{\text{err}}^{-1}$: averaging 3 ConvNeXts (`r_resid = 0.96–0.975`) with 1 `SuperBloom-L` (`r_resid = 0.89`) gives 75% weight to correlated ConvNeXt errors! Furthermore, `lin` class probabilities carry sharp non-linear separation for rare phenotypes (`CD19+` B cells, `CD123+` pDCs), but raw probability averaging distorts regression linearity. Rank-Gaussian alignment linearizes monotonic distortions across heads/families before stacking, immediately harvesting orthogonal ViT + ConvNeXt + lineage signal.
- **Expected gain:** `+0.015 to +0.035` on `min8` (`0.4383 -> 0.455–0.475`); `+0.01 to +0.025` on 6-lineage `bal_raw`/`macro_prauc`.
- **Cheapest falsifier (GPU-h):** `<0.1 GPU-h` (<10 min CPU/single-GPU script on *already-saved* `N148` + `N150` + `N151` predictions).
- **Build cost:** Very low (~100 lines Python/sklearn).

---

### Idea 5 — LF-Contour Concentric Radial-Shell Pooling + Morphological Invariants *(Contradicts global average / `[CLS]` spatial pooling)*
- **Mechanism:** Replace global average pooling (`GAP`) in ConvNeXt / ViT necks with a **cell-centric concentric radial pooling neck** computed purely from the LF image (zero fluorescence):
  1. Estimate cell centroid and effective radius $R$ from the LF brightfield/DPC optical-energy contour (differentiable soft threshold on $|\text{DPC}| + |\text{BF} - \text{bg}|$).
  2. Pool final spatial feature maps $F \in \mathbb{R}^{C \times H \times W}$ separately across 4 concentric rings: **nuclear core** ($[0, 0.35R]$), **perinuclear/granule ring** ($[0.35R, 0.70R]$), **membrane/refractive rim** ($[0.70R, 1.05R]$), and **outer halo check** ($[1.05R, 1.40R]$), concatenated with explicit LF physical scalars (cell area, eccentricity, integrated optical phase $\int |\text{DPC}|$, darkfield/brightfield ratio, radial scattering entropy) and projected into the shared latent $z$.
- **Why it works from first principles:** Immunophenotyping by label-free microscopy hinges on radial subcellular structure: small resting B cells (`CD19+`) vs T cells (`CD3+`) vs cytotoxic NK cells (`CD56+`) vs pDCs (`CD123+`) differ primarily in **N/C ratio**, **perinuclear granule/ER density**, and **membrane ruffling**—all functions of normalized radius $r/R$. Standard `GAP` averages core, granules, membrane, and background pixels together, destroying radial structure while forcing the backbone to burn capacity learning rotation invariance. Concentric ring pooling is **analytically $SO(2)$-invariant** and preserves exact radial compartment signatures.
- **Expected gain:** `+0.02 to +0.04` on `min8` (`CD19`, `CD56`, `HLA-DR`); `+0.02 to +0.03` on 6-lineage balanced accuracy.
- **Cheapest falsifier (GPU-h):** `1.5–2.5 GPU-h` (extract frozen spatial feature maps `F(x)` from existing `ConvNeXt-B` / `SuperBloom-L` on `b1to0` + `b0to1`, train only the radial-pooling neck + heads).
- **Build cost:** Low-Medium (~120 lines: LF radial mask generator + 4-ring pooling neck).

---

### Idea 6 — Cross-Illumination Optical Transfer (CIOT) + Within-Slide Contrastive SSL *(Contradicts blind LED-drop without conditioning & slide-naive SSL)*
- **Mechanism:** Continual-SSL pretrain the 24-ch backbone (strictly on training draw + external non-held-out LF images) with two optical physics objectives:
  1. **Geometry-Conditioned Cross-Illumination Transfer:** Given a subset of LEDs (e.g., brightfield + 2 DPC axes) **plus explicit LED-position/angle presence embeddings** (never blind zeroing as in `K075`), reconstruct the held-out high-angle darkfield and orthogonal DPC channels of the cell.
  2. **Within-Slide Hard-Negative VicReg/Contrastive Invariance:** Enforce invariance of the shared latent $z$ across $D_4$ LED-coupled rotations and mild defocus jitter while drawing contrastive negatives strictly from **other cells on the same slide**.
- **Why it works from first principles:** Reconstructing darkfield Mie scattering from brightfield/DPC forces the encoder to infer 3D subcellular refractive-index gradients (granules, ER/Golgi for `CD123`, chromatin density for `CD19`), whereas conditioning on LED geometry embeddings avoids the channel-dropout feature collapse observed in `N150`/`K075`. Drawing contrastive negatives **within the same slide** eliminates slide-level illumination/background shortcuts by mathematical construction—without per-slide delta heads (`K058`) or adversarial domain discriminators (`DANN`, `K018`) that erase rare cell types.
- **Expected gain:** `+0.025 to +0.045` on `min8` (`CD123`, `CD19`, `CD56`) and stronger transfer to `Cleanet A8`.
- **Cheapest falsifier (GPU-h):** `8–12 GPU-h` (10-epoch continual SSL on `b1to0` train draw only for `ConvNeXt-B` 24-ch, followed by standard inductive `b1to0` fine-tune).
- **Build cost:** Medium (~200–250 lines: LED-conditioned cross-channel reconstruction head + within-slide negative sampler).

---

### Idea 7 — Prototype-Anchored Mixture-of-Experts Decoder Unifying 6 Lineages & 8 Multimodal Markers *(Contradicts decoupled linear/MLP heads)*
- **Mechanism:** Replace independent linear/ResMLP marker heads with a **shared $K$-phenotype ($K = 12\text{–}18$, grouped into the 6 lineages) Prototype-Mixture Decoder** over the shared latent $z$:
  - Soft phenotype posteriors $p(c=k \mid z) = \text{softmax}(-\|z - \mu_k\|^2_{M_k}/\tau + \log \pi_k)$ produce the **6-lineage classification** (summed within each lineage, logit-adjusted for rare classes).
  - Continuous markers decode as a **mixture of local linear experts** over those same phenotypes:
    $$\hat{y}_m(z) = \sum_{k=1}^K p(c=k \mid z)\,\big(\alpha_{k,m} + w_{k,m}^\top (z - \mu_k)\big)$$
    where prototype offsets $\alpha_{k,m}$ are initialized (and lightly regularized) from empirical Cleanet/S-BIAD452 cluster means (no hard-coded biological rules).
- **Why it works from first principles:** Markers like `HLA-DR` (high in B cells *and* monocytes/pDCs) and `CD16`/`CD56` are **non-monotonic and multimodal** across leukocyte morphology. A single global linear readout $\hat{y}_m = w_m^\top z$ forces unrelated cell types onto one hyperplane, degrading `HLA-DR` (`0.491`) and `CD56` (`0.543`). A prototype-mixture readout is piecewise-linear per morphological sub-cluster, handling multimodal marker expression natively while letting 6-lineage boundaries and continuous marker regressions mutually reinforce the same latent geometry.
- **Expected gain:** `+0.025 to +0.05` on `min8` (`HLA-DR`, `CD19`, `CD56`); `+0.015 to +0.03` on 6-lineage `bal_raw` (`>68%`).
- **Cheapest falsifier (GPU-h):** `1.5 GPU-h` (drop-in head swap on frozen/fine-tuned `ConvNeXt` + `SuperBloom-L` embeddings for `b1to0` + `b0to1`).
- **Build cost:** Low (~100 lines PyTorch module).

---

## 2. Constraint & Refuted-Direction Verification

| Idea | No Virtual Staining | Strictly Inductive | No Fluorescence Input / Clean `v10` Labels | No Hard-Coded Bio Rules | Avoids `K057` / `K058` / `K075` / `K018` / `K048` / `N146` |
|---|---|---|---|---|---|
| **1. Noise-Gated Rank + Tail Loss** | Yes | Yes (train-slide MAD only) | Yes | Yes | Yes (no per-slide delta head `K058`) |
| **2. 3-Ch Basis + High-LR 24-Ch ViT Adapter** | Yes | Yes | Yes | Yes | Yes (keeps all 24 ch, no blind drop `K075`) |
| **3. Cleanet/S-BIAD452 Joint Prior Imputation** | Yes | Yes (train splits only) | Yes (zero FL at test) | Yes (learned prior) | Yes (uses joint Cleanet/S-BIAD452, not raw `BBBC045` dilution `N146`) |
| **4. Train-Draw Rank-Gaussian Stacking** | Yes | Yes (train-draw CV only) | Yes | Yes | Yes (no `K048` test-slide calibration; not single-teacher OOF `N143`) |
| **5. Concentric Radial-Shell Pooling** | Yes | Yes | Yes (LF contour only) | Yes | Yes (preserves full latent, not 32-d bottleneck `K057`) |
| **6. CIOT + Within-Slide Contrastive SSL** | Yes | Yes (held-out draws excluded) | Yes | Yes | Yes (LED-geometry embeddings avoid `K075`; within-slide negs avoid `K018` DANN) |
| **7. Prototype-Mixture Unified Decoder** | Yes | Yes | Yes | Yes (data-driven $\alpha_{k,m}$) | Yes (shared high-d latent, not `K057`) |

---

## 3. Recommended Fast-Falsification Sequence (Cheapest First)

1. **Immediate (`<0.1 GPU-h`):** Run **Idea 4** (rank-Gaussian + cross-family stacking) on existing `N148` + `N150` + `N151` saved predictions to test immediately whether calibrated cross-family fusion crosses `min8 = 0.4478`.
2. **Cheap head/loss probes (`~5–7 GPU-h` total):** Test **Idea 1** (noise-gated rank+tail loss), **Idea 7** (prototype-mixture head), and **Idea 5** (radial-shell pooling) independently on `ConvNeXt-B` / `SuperBloom-L` over `b1to0` + `b0to1`.
3. **Core representation & supervision upgrades (`~8–10 GPU-h` total):** Combine winning loss/head with **Idea 3** (Cleanet + S-BIAD452 joint-marker prior imputation for BSCCM missing slides) and **Idea 2** (3-ch optical basis + high-LR LED-equivariant 24-ch adapter into `SuperBloom-L`).
4. **SSL upgrade (`~8–12 GPU-h`):** If `CD19`/`CD123` cross-draw residual error remains bottlenecked by 24-ch backbone features, run **Idea 6** (CIOT + within-slide VicReg).
