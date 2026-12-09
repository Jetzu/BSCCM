# Outsider Problem-Solver Report — N133 (`min8 >= 0.80` from Shared LF Latent)

## First-Principles Reframing
Moving `CD19` from `0.376` (`Plain-5: 0.420`) to `>= 0.80` requires ~4× more explained variance ($R^2: 0.18 \to 0.64$). Four compounding walls block the current pipeline on `CD19` (.376), `HLA-DR` (.491), `CD56` (.543), and `CD123` (.635):
1. **1-slide-per-marker confounding & sparse 1-of-8 MSE:** Independent MSE heads mask 7/8 coordinates and ignore the **nonlinear multimodal 8D cytometry manifold** (linear co-expression in N127/N132 failed because it averaged disjoint cell types).
2. **1-donor training bottleneck:** Training on one draw (`b0` or `b1`) confounds donor/slide optics with biology.
3. **Physics-blind RGB CNNs:** Raw 24-LED stacks ignore **defocus-induced angular channel shear**, nonlinear **quantitative phase (QPI)/DPC**, **LED-coupled rotation symmetry**, and **stride-4 aliasing** of 1–2 px granules/chromatin.
4. **Tail dilution & FOV drift:** Uniform MSE spends >95% of rare-marker gradients fitting negative-cloud autofluorescence and FOV-level offsets.

All six ideas strictly obey `declined.md`: inductive only (K030), no test-slide calibration beyond N005 (K048), zero hand-coded lineage rules, zero inference metadata, no Cleanet A8 BM (K059), no narrow marker-AE bottleneck (N131), no per-slide FiLM/heads (N128), `--w-cls 0` on `b01` (N130).

---

### 1. Observed-Coordinate Marginal Likelihood on a Learned 8D Copula-Mixture + Unbalanced OT
*Contradicts:* independent 1-of-8 masked scalar MSE heads.
- **Mechanism:** Fit an unsupervised **$K=32$ full-covariance GMM (or flow) copula** $p_{\text{ext}}(u_1,\dots,u_8)$ on external **peripheral blood** datasets (Cleanet PBMC + S-BIAD452; excluding BM A8). By Sklar's theorem, map the copula to the BSCCM **training draw's** 8 empirical 1D marginals (EM-reweighting $\pi^*_k$ to match all 8 training marginals). Keep the full visual latent $z = f_\theta(x)$ (avoiding N131's 32-d collapse) and decode via a Mixture-of-Experts readout $\hat{y}(z) = \sum_k q_\psi(k \mid z)(\mu_k + \Delta y_k(z))$. Train cell $i$ (observed marker $m$) with **exact missing-data marginal log-likelihood**:
  $$\mathcal{L}_{\text{marg}} = -\log \sum_{k=1}^K q_\psi(k \mid z_i)\,\mathcal{N}(y_{i,m}; \mu_{k,m}, \sigma^2_{k,m})$$
  plus mini-batch **Unbalanced Sinkhorn OT** aligning predicted 8D clouds $\{\hat{y}(z_i)\}$ to the reweighted training-draw mixture.
- **Why it breaks the plateau:** Multimodal Bayes' rule never pulls `CD14+ HLA-DR+` monocytes toward `CD19+`. Instead, `Slide_HLA-DR`, `Slide_CD3`, and `Slide_CD16` become **cross-slide supervision for `CD19` and `CD56`** (non-monocyte lymphoid `HLA-DR+` trains the B-cell component; lymphoid `CD16+ CD3-` trains CD56dim NK), breaking the 1-slide confound while $\sigma^2_{k,m}$ absorbs negative-cloud noise.
- **Expected gain:** `+.08` to `+.16` on `CD19`; `+.07` to `+.14` on `HLA-DR`/`CD56`; `+.04` to `+.08` on `CD123`.
- **Cheapest falsifier:** **2–3 GPU-h.** Fit $K=24$ copula-GMM on Cleanet PBMC + S-BIAD452; run 1-seed ConvNeXt-L (`plain`, `--w-cls 0`) on `b01`/`b10` with $\mathcal{L}_{\text{marg}}$ vs MSE.
- **Build cost:** Low–Medium (~1 day).

### 2. Per-Cell Heteroscedastic Energy-Based / Score-Based Joint Bayesian Decoding
*Contradicts:* single-pass feedforward independent marker regression.
- **Mechanism:** Predict heteroscedastic $(\mu_m(z), \sigma_m^2(z))$ from shared latent $z$. At inference, for **each test cell independently** (strictly inductive), compute the posterior mean under:
  $$E(y \mid z) = \sum_{m=1}^8 \frac{(y_m - \mu_m(z))^2}{2\sigma_m^2(z)} - \lambda \log p_{\text{ext}}(T_{\text{train}}(y))$$
  via 20-step Langevin/reverse-ODE decoding using an 8D flow/GMM prior learned on Cleanet PBMC + S-BIAD452 and rank-calibrated solely on the training draw.
- **Why it breaks the plateau:** High-precision markers (`CD16` .90, `CD14` .84, `CD3` .80, `CD45` .78) have tiny $\sigma_m^2(z)$ and pin each cell onto the valid nonlinear 8D intersection, while weaker markers fuse constructively and **average out uncorrelated 1-slide overfitting noise** across 5 training slides.
- **Expected gain:** `+.05` to `+.12` on `CD19`/`HLA-DR`/`CD56` immediately on existing latents; larger paired with Idea 1.
- **Cheapest falsifier:** **< 0.2 GPU-h (zero retraining).** Run directly on existing `Plain-5`/`E14-wcls0` test predictions with training-draw empirical $\sigma_m^2$ + Cleanet PBMC/S-BIAD452 prior.
- **Build cost:** Very low (~0.5 day).

### 3. Exact Within-Draw Multi-Slide Optimal Transport & Optical Style Mixing
*Contradicts:* treating the 8 single-marker training slides as unaligned datasets.
- **Mechanism:** Within one training draw, all 8+ slides are **aliquots of the exact same donor blood tube** — every distributional difference in $z$ across slides is **100% optical/slide nuisance** with zero biological proportion shift (unlike cross-donor DANN, K018). Enforce **multi-marginal Sinkhorn alignment** on $z$ across training slides (no per-slide FiLM/heads, avoiding N128 collapse), paired with **cross-slide low-frequency 2D-FFT amplitude style mixing** transplanting Slide $s'$ optical spectra onto Slide $s$ labeled cells.
- **Why it breaks the plateau:** Exposes single-slide `CD19`/`HLA-DR`/`CD56`/`CD123` cells to 8+ real optical slide shifts during training, turning the training draw into an exact domain-generalization simulator for unseen draws.
- **Expected gain:** `+.03` to `+.08` cross-draw lift on weak markers; multiplicative with Idea 1.
- **Cheapest falsifier:** **1.5–2 GPU-h.** 10-min linear slide-ID probe on frozen `Plain` training latents (confirming leakage >12.5% chance), then 1-seed ConvNeXt-L with slide Sinkhorn + FFT mixing.
- **Build cost:** Low (~0.5–1 day).

### 4. Physical Virtual-BF/DF Optical Bridge to Multi-Donor Datasets (S-BIAD452 + S-BIAD505 + Cleanet PBMC)
*Contradicts:* unaligned two-stem pooling (which splits backbone capacity into disjoint instrument subspaces).
- **Mechanism:** BSCCM's 24 LEDs are a physical superset of IFC brightfield + darkfield/SSC. Learn a **low-rank forward projection** $W_{\text{phys}} \in \mathbb{R}^{C_{\text{ext}} \times 24}$ (+ PSF/scale matching) projecting BSCCM into **virtual BF+DF** entering a **single shared stem** trained across multi-donor 8–26-marker `S-BIAD452` + `S-BIAD505` + `Cleanet PBMC` (no BM), plus a **residual 24-ch branch** and **label-conditioned latent OT** aligning BSCCM to external latents by observed marker. Use the aligned multi-donor ensemble to generate calibrated **8-of-8 dense soft targets** on BSCCM training cells.
- **Why it breaks the plateau:** Breaks the **1-donor bottleneck** (naive two-stem S-BIAD452 already gave `+.040` on `b01 CD19` in N128) by forcing physically matched cross-instrument sharing and densifying 1-of-8 labels to 8-of-8.
- **Expected gain:** `+.06` to `+.14` on `CD19`, `CD56`, `HLA-DR`, `CD123`.
- **Cheapest falsifier:** **3–4 GPU-h.** Train BF+DF encoder on S-BIAD452 (+ S-BIAD505/Cleanet PBMC) with PSF/scale aug; sum BSCCM BF and DF LEDs into virtual BF+DF and evaluate **zero-shot Pearson $r$** on BSCCM `b0`/`b1` ($r > 0.30$ on weak markers validates the bridge).
- **Build cost:** Medium (~1.5–2 days).

### 5. Per-Cell Differentiable Light-Field Autofocus + QPI/DPC/Mie Stem + Physics-Coupled $D_4$ Equivariance
*Contradicts:* raw 24-ch additive CNN stems and phase-breaking spatial flips.
- **Mechanism:** Axial defocus $\Delta z$ shifts LED channel $k$ laterally by $\Delta z \cdot \vec{v}_k$, breaking fixed-pixel cross-channel alignment across draws. Build a strictly **per-cell** (zero slide stats) front-end: (1) learn global shift vectors $\{\vec{v}_k\}$ on the training draw and predict per-cell $\hat{z}_i$ (or 5-plane focal stack) to refocus all 24 LEDs; (2) compute per-cell border-normalized Beer-Lambert $-\log(I_k/I_{\text{border},k})$, opposite-LED **DPC** $(I_k - I_{-k})/(I_k + I_{-k})$, Fourier-integrated **QPI dry-mass** $\hat{\phi}(x,y)$, and **radial NA Mie-scattering moments**; (3) apply **physics-coupled $D_4$ augmentation** permuting LED channels jointly with spatial flips/rotations so phase sign stays intact.
- **Why it breaks the plateau:** Eliminates cross-draw focus shift and exposes refractive-index chromatin texture (B vs T) and high-NA granule scattering (NK/basophil).
- **Expected gain:** `+.04` to `+.10` on `CD19`, `CD56`, `CD123`.
- **Cheapest falsifier:** **2–3 GPU-h.** 10-min `b0`-vs-`b1` cross-channel shift & flip-sign audit, then 1-seed ConvNeXt-L with DPC/QPI + coupled $D_4$ + per-cell refocusing.
- **Build cost:** Medium (~1.5 days).

### 6. Stride-1 Sub-Micron Wavelet-Scattering + Log-Polar Encoder & Within-FOV Pairwise Tail Loss
*Contradicts:* stride-4 ImageNet patchification and global uniform MSE.
- **Mechanism:** (1) Replace ConvNeXt's `4x4 stride-4` stem (aliasing 1–2 px NK/basophil granules and B-cell chromatin/microvilli) with a **stride-1 high-res stem** + **2D wavelet-scattering** branch + **cell-centered log-polar $(\log r, \theta)$ branch** (circular $\theta$-convs for exact $SO(2)$ equivariance aligning nucleus, rim, cytoplasm, membrane), fused into $z$. (2) Keep clean `v10` labels and zero test-time FOV parameters, but group training batches by FOV and minimize **within-FOV pairwise difference loss** $w_{ij}\big((\hat{y}_i - \hat{y}_j) - (y_i - y_j)\big)^2$ (algebraically canceling additive FOV drift without `tpfov`'s damaging head), weighting positive-tail vs size-matched same-FOV hard negatives 50/50 plus a small global Pearson-$r$ anchor.
- **Why it breaks the plateau:** Lifts the sub-micron resolution ceiling while focusing gradients off negative-cloud autofluorescence/FOV drift onto B-vs-T and NK-vs-T boundaries.
- **Expected gain:** `+.04` to `+.09` on `CD19`, `CD56`, `CD123`, `HLA-DR`.
- **Cheapest falsifier:** **2 GPU-h.** 1.5 GPU-h for within-FOV tail loss on standard ConvNeXt-L + 15-min Nyquist/2 low-pass ablation before building the stride-1/log-polar encoder.
- **Build cost:** Loss ~0.5 day; Encoder ~1.5 days.

---

### Cheapest-First Falsification Ladder (~12 GPU-h Total)
1. **Idea 2 (0.2 GPU-h):** Zero-retraining nonlinear 8D Bayesian decoding on `Plain-5` predictions.
2. **Idea 3 slide-probe + Idea 5 defocus/flip audit (0.3 GPU-h):** Verify slide leakage and optical shift/flip bugs.
3. **Idea 1 + Idea 3 + Idea 6-loss (4 GPU-h):** Single-seed ConvNeXt-L (`plain`, `--w-cls 0`) combining Copula-Mixture Likelihood, Within-Draw Slide OT, and Within-FOV Tail Loss.
4. **Idea 4 zero-shot bridge (3–4 GPU-h):** Virtual-BF/DF transfer from S-BIAD452/S-BIAD505/Cleanet PBMC.
5. **Idea 5 + Idea 6-encoder (4 GPU-h):** Physics refocus/QPI/DPC + stride-1/log-polar encoder to raise intrinsic SNR toward `min8 >= 0.80`.
