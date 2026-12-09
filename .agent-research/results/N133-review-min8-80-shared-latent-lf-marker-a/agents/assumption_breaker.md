# Assumption Breaker Report — BSCCM Review N133

## 1. Hidden Assumptions & Cheapest Falsifiers

| Domain | Hidden Assumption (`train_lf.py` / Practice) | Why It Hurts `min8` / `HLA-DR` | Cheapest Falsifier |
| --- | --- | --- | --- |
| **Data/Labels** | Raw `Y` (`targets_v5cx_v10.npz`) is pure cell biology in training (`L992`). | `CD19` (`fovVarShare .61/.47`) & `CD56` (`.42/.36`, `diagnosis.md`) are ~half FOV noise; global MSE fits background shortcuts over B/T/NK morphology. | 1-seed `ConvNeXt-B400` with within-FOV demeaned target loss (~0.8 GPU-h). |
| **Input/Framing** | Full `128×128` crop (`zoom=1, dual_zoom=1`, `L17,28`) + 24 constant `1.0` presence planes (`L688-690`). | Lymphocytes are ~25–35 px (~7% area); 85%+ background feeds FOV shortcuts while stride-4 patchify blurs B-vs-T chromatin (`within-lymph CD19 r=.48-.53`). | `dual_zoom=2` + train-only outer-border mask (`r>40 px`) on `B400` (~0.8 GPU-h). |
| **Representation** | Single global avg-pool -> `nn.Linear(NF, K)` (`L525`) for all 13 targets. | Avg-pooling dilutes fine granules/chromatin; linear head conflates coarse lineage (`CD16`/`CD14`) with rare/fine states (`CD19`/`HLA-DR`/`CD123`). `GOAL.md` allows nonlinear readouts from one shared latent (unlike N131's 32-d AE bottleneck). | Frozen `features.npz` (`L941`) MLP vs linear OOF probe (0.1 GPU-h), then residual MLP head (~0.8 GPU-h). |
| **Loss** | Unweighted mean over all 13 batch-present targets (`reg[m.any(0)].mean()`, `L992`), optimizing MSE not Pearson `r`. | 5/13 (38%) gradient goes to `autofl`+`grp:*`; dividing by `m.sum(0)` gives 1 noisy `CD19` cell the same weight as 100 `CD16` cells (high variance). MSE penalizes FOV offsets over rank ordering. | `w_autofl=0.05`, `grp:*` weight `0.25`, single-marker upweight + stratified batch Pearson (~0.8 GPU-h). |
| **Sampling/Opt** | Uniform IID `bs=256`, 10 ep, `enc_lr_mult=1.0`, no head warmup/LLRD/EMA (`L280,676,1095`). | Gives `<1` B cell/batch (`CD19`) and `<0.3` pos/batch (`CD123`, `diagnosis.md`); full encoder LR at ep 0 erodes SSL (`B200->B400` gave `+.047` CD123, `+.038` CD19); raw last-epoch eval inflates seed SD (`.0175`/`.0226`, `GOAL.md`). | Target-stratified pos-enriched sampler + 1-ep warmup + LLRD + EMA on `B400` (~1.5 GPU-h). |
| **Augmentation** | BSCCM gets ONLY `±4 px` circular `torch.roll` (`gpu_norm.py:34-35`, `L324`) and no TTA, while IFC/Cleanet get full D4 (`L709-718,798-807`). | `torch.roll` injects wrap-around edge ghosts; zero rotational/channel-drop invariance lets models overfit slide LED bias. | Reflect-pad + isotropic-channel D4 + directional-channel dropout + TTA (~0.8 GPU-h). |
| **External Priors** | `coexp_loss` is linear, lymph-only, mixing raw `y` & detached `p` in one batch z-score (`coexp.py:108-129`); external stems use marginal linear affine (`L562,606`) & mix Cleanet BM (`HD BM 1/2`, `L78`). | Linear slopes across multimodal lineages leak (`CD19~+.25*CD123+.19*CD14` collapsed CD19 `.384->.139`, `declined.md` #3); lymph-only ignores Gran-vs-Lymph HLA-DR shift; BM hurt CD123 `.641->.570` (`attempts.md` N132). | (a) N132 Arm D with `--ext-cleanet-donors "HD PBMC"` only (~0.8 GPU-h); (b) nonlinear GBDT/MLP `q(HLA-DR|others)` on Cleanet PBMC (CPU, 10 min). |
| **Eval/Ensemble** | `E14` averages raw-scale `tpfov`/`cytoland` members (`attempts.md` N130); raw v10 `min8=.80` assumed model-reachable. | `tpfov`/`cytoland` drop CD19 `-0.03` (`Plain-5 .420` vs `E14-wcls0 .391`, `declined.md` #5). Mathematically, `fovVarShare=.61/.47` caps a **pure bio oracle** (`p=y_cell`) at `sqrt(1-fovVarShare) = .624/.728` (mean **`.676`**); primary null ceiling `.749 < .80` (`CD56 .763`, `diagnosis.md`). | CPU audit: plain-only source-SD-standardized ensemble + between/within-FOV split (`0 GPU-h`, 15 min). |

---

## 2. Pre-Mortem: "3 Months Later, `min8 <= 0.43` and `HLA-DR <= 0.52` — Why?"

1. **v10 FOV-Noise Ceiling Trap:** Chasing raw v10 `CD19` ignored that `fovVarShare=.61/.47` bounds any non-cheating cell-intrinsic model at `r <= .676` (conservative null ceiling `.42`, `diagnosis.md`). Training with raw-`Y` MSE kept fitting non-transferable FOV background, stalling `CD19` at `.42–.43`.
2. **Distilling Blind Teachers:** Noisy-student (`N040`) lowered variance but couldn't pass `.43` because source teachers only reached `within-lymph CD19 .48–.53` and `HLA-DR .21–.26`; without finer optical resolution or cross-lineage external supervision, students cloned teacher blindness.
3. **HLA-DR Capped by Linear Lymph-Only Priors:** Linear `coexp.py` hit N127's `.522` wall because linear regression cannot safely route multimodal markers without poisoning `CD19`/`CD56`, and lymph-only gating missed the Gran-vs-Lymph draw-shift offset (`diagnosis.md`).
4. **Sparsity + SSL Erosion:** Uniform `bs=256` starved `CD19`/`CD123` positives while un-warmed `enc_lr_mult=1.0` overwrote fine `B400`/`L350` SSL chromatin features.
5. **External Tissue & Alignment Mismatch:** Cleanet BM (`HD BM 1/2`) and brittle marginal linear affines diluted cross-instrument gains to `+.01–.02`.

---

## 3. Bold Ideas (All Respecting `declined.md`)

### Idea 1 [Paradigm — Contradicts Raw-`Y` MSE & Full-Crop Pooling]: FOV-Demeaned Cell-Centric Alignment + Border-Masked Dual-Zoom
- **Mechanism:** Keep inputs & eval labels untouched (`RULES.md`, K048). Training only: (a) use `FOVBatchSampler` on single-antibody slides with hybrid **within-FOV demeaned MSE/Pearson** (`0.7`) + global MSE (`0.3`), decoupling biological rank from FOV drift without `tpfov`'s broken per-FOV params; (b) pair `128×128` + cell-centered `dual_zoom=2` (`64×64->128×128`) + **train-only stochastic outer-border mask (`r>40 px`)** to kill background shortcuts.
- **Bottleneck moved:** Starves `fovVarShare (.61/.47)` shortcuts and doubles spatial resolution on the ~25 px lymphocyte nucleus (`CD19 within-FOV .576` vs `.391`; `CD56 .590/.682`).
- **Expected gain:** `CD19 +.03–.06` (`.42->.45–.48`), `within-FOV CD19/CD56 +.05–.09`, `CD123/HLA-DR +.02–.04`.
- **Cheapest falsifier:** 2-seed `ConvNeXt-B400` (`b10`+`b01`): **~1.6 GPU-h**. **Build cost:** Low-Med (~0.5 d).

### Idea 2 [Paradigm — Contradicts Linear/Lymph-Only Priors & N131 AE]: Nonlinear Cross-Lineage External Manifold Imputation -> Uncertainty-Weighted Distillation
- **Mechanism:** Preserve full image latent (no N131 32-d collapse). Fit a **nonlinear conditional model `q_phi(y_j | y_obs)`** (masked MLP/GBDT) strictly on **Cleanet `HD PBMC` + S-BIAD452** (no BM, no hand-coded rules). For every BSCCM source cell, fuse its 1 real label + plain multi-arch teacher predictions into **asymmetric, uncertainty-weighted dense 8-marker targets `(PY, PW)` across ALL lineages** (Lymph, Mono, Gran, pDC/Baso): `PW_ij` scales with Cleanet OOF `R²` and inverse variance—giving cross-lineage `HLA-DR` targets on every single-antibody slide (fixing B-vs-T routing AND Gran-vs-Lymph draw shift) while anchoring `CD19`/`CD56` positive tails to real BSCCM+S-BIAD452 labels. Distill into one `B400`/`L` student.
- **Bottleneck moved:** Fixes 1-of-8 sparsity (8× denser labels on 120k–228k cells) + nonlinear cross-lineage `HLA-DR` routing without linear leakage (`N127`/`N132`).
- **Expected gain:** **`HLA-DR +.08–.16`** (`.498->.58–.66`, shattering `.52`); `CD19/CD56/CD123 +.02–.05`.
- **Cheapest falsifier:** Fit `q_phi` on Cleanet `HD PBMC` (CPU 10 min, check OOF `R²` vs linear) + 1-seed `B400` student (`b10`+`b01`): **~1.0 GPU-h**. **Build cost:** Med (~1 d; adds per-cell `PW` to `--pseudo`).

### Idea 3 [Paradigm — Contradicts Uniform IID Fine-Tuning & Linear-Only Readout]: Positive-Enriched Stratified Batching + Warmup/LLRD + Residual MLP + EMA
- **Mechanism:** (a) Replace uniform `shuffle=True` (`L280`) with **single-marker stratified batching** guaranteeing `>= 24` cells/marker and `>= 4–8` high-tail positives (`CD19+`/`CD123+`/`CD56+`) per batch (15–25× pos SNR); (b) set `w_autofl=0.05`, `grp:*=0.25`, add **batch Pearson loss** (now low-variance with `>= 24` cells/marker); (c) 1-ep head warmup + ConvNeXt stage LLRD (`0.65`) + 2-layer residual GELU MLP readout from shared latent + weight EMA (`0.995`).
- **Bottleneck moved:** Ends `<0.3 pos/batch` (`CD123`) & `<1 B-cell/batch` (`CD19`) starvation, preserves SSL `B400`/`L350` features, halves seed SD (`.0175->~.009`).
- **Expected gain:** **`CD123 +.04–.08`** (`.64->.68–.72`), `CD19/CD56 +.02–.04`, `HLA-DR +.02–.03`.
- **Cheapest falsifier:** 2-seed `B400` (`b10`+`b01`): **~1.5 GPU-h**. **Build cost:** Low (~0.5 d).

### Idea 4 [Paradigm — Contradicts Flat 48-ch Input & BM Multi-Stem]: Optical-Physics Bridged Stem + PBMC-Only Cleanet + S-BIAD452 with Reflect-Pad/Isotropic-D4
- **Mechanism:** (a) Replace wrap-around `torch.roll` (`gpu_norm.py:35`) with reflect-pad + full D4 on isotropic channels (BF, full DF, phase) + stochastic directional-channel drop; (b) compute differentiable **optical-physics summary channels** inside layer 1 (DF/BF ratio ~ SSC/FSC, DPC gradient magnitude, phase variance) to share early morphology filters with S-BIAD452 `(BF1,BF2,SSC)` & Cleanet `(LightLoss,FSC,SSC)`; (c) drop `HD BM 1/2` (`--ext-cleanet-donors "HD PBMC"` only) + monotone quantile/spline alignment upweighting `CD19`/`HLA-DR`/`CD56`/`CD123`.
- **Bottleneck moved:** Extends N128's S-BIAD452 `CD19` gain (`+.019` on ConvNeXt-L) with Cleanet PBMC `HLA-DR`/`CD123` without BM mismatch (`N132` Arm D).
- **Expected gain:** `CD19 +.03–.05`, `HLA-DR +.04–.08`, `CD56 +.03–.05`, restoring `CD123 >= .65`.
- **Cheapest falsifier:** 1-flag `--ext-cleanet-donors "HD PBMC"` + S-BIAD452 + reflect-pad/D4 on `B400` (`b10`+`b01`): **~1.2 GPU-h**. **Build cost:** Low (~2 h falsifier), Med (~1 d physics stem).

### Idea 5 [Immediate Free Win + Metric Governance]: Plain-Only Source-Standardized Ensemble + Co-Primary Ceiling Audit
- **Mechanism:** Drop `tpfov`/`cytoland` from `E14` and average plain multi-arch models (`ConvNeXt-L/B400`, `N128 L+IFC`, `N129`) after **source-draw SD standardization** (zero test leakage). Present the mathematical proof (`r_bio_ceiling=.676`, `r_max=.749 < .80` on v10 `CD19`) to confirm tracking within-FOV `min8` + external PBMC/whole-blood `min8` alongside v10 `min8`.
- **Bottleneck moved:** Eliminates `-0.03` ensemble drag (`0 GPU-h`) and prevents optimizing against an impossible v10 noise floor.
- **Expected gain:** Immediate `min8 +.03–.04` (`.391->.425–.435`, clearing `.411` stall bar).
- **Cheapest falsifier:** CPU script on saved `eval_preds.npz`: **0 GPU-h** (15 min). **Build cost:** Trivial (~2 h).
