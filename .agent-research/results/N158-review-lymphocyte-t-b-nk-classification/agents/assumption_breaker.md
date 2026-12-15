# N158 Assumption Breaker Report

## 1. Broken Hidden Assumptions

### A. Data & Assay Physics ("One single-stain marker = One pure lineage")
- **`CD56 != NK` and `CD16 != Neutro`:** `compute_bsccm_lineage_gates` (`bsccm/lineage.py:43-69`) equates `single:CD56 > thr` with `NK` and `single:CD16 > thr` with `Neutro`. Biologically, `CD56` marks `CD3+ CD56+` NKT/activated CD8 T cells and `CD56^dim` NK cells overlap the negative peak, while `CD16` is expressed on dominant `CD56^dim CD16+` NK cells and non-classical monocytes.
- **`diagnosis.md` neutrophil proxy is circular:** Defining neutrophils on `split-2` as `grp:CD16 > grp:CD3/CD19/CD56` (`diagnosis.md:14`) misclassifies `CD16+ CD56^dim` NK cells as neutrophils—especially given known `CD16` crosstalk history (`GOAL.md:15`).
- **FOV offset corruption hits continuous `r`, not just binary gates:** `diagnosis.md` isolates `ONLY_GLOB` FOV spikes (`31.6%` of Draw-0 `CD19+` in `62 / 2,859` FOVs) for classification, assuming `targets_v5cx_v10.npz` continuous regression is fine. Yet `~97%` of `single:CD19` cells are negatives whose FOV background/autofluorescence variance dominates Pearson `r` (squared deviations), capping `CD19` and `CD56` `min8`.

### B. Gating Labels & Head Structure
- **6 independent binary logits vs 6-way `argmax`:** On BSCCM, `masked_focal_bce` and `multilabel_logit_adjusted_focal` (`bsccm/lineage.py:119-170`) supervise only **1 active column per single-stain slide** with zero cross-lineage competition. Taking 6-way `argmax` compares uncalibrated log-odds whose scales reflect `pos_w_cap=20.0` (under-weighting `1.5–3.6%` `B` cells, where true inverse prevalence is `~28–67x`) and label noise.
- **`complementary_lineage_nll` (`bsccm/lineage.py:172-189`) has an unsupervised sink:** The 7th (`Other/Eos`) logit receives zero positive labels (`m_bin` has 6 columns), absorbing negative gradient while `B` remains capped at `pos_weight <= 20`.
- **Masking `ONLY_GLOB` discards hard neutrophil negatives:** Dropping `ONLY_GLOB` cells (`diagnosis.md:31`) removes the exact neutrophil lookalikes from `CD19` training instead of relabeling them `y_B = 0`. Meanwhile, `CD56` `ONLY_WF` cells (`280` Draw-0, `805` Draw-1) are assumed to be dim NK without verifying absence of `CD3+` NKT or FOV edge artifacts.

### C. Representation & Shared-Latent Alignment Disconnect
- **Lymphocyte classification != `GOAL.md` `min8`:** `N156` lifted `S-BIAD452 CD19` to `0.4896` and `LymphoMNIST` to `95.28%`, yet BSCCM `min8` stayed flat (`0.4245` standalone). Why? `min8` requires continuous prediction across `CD19` (`0.376` E14), `HLA-DR` (`0.491` E14; `0.5056` N153), `CD56` (`0.543`), and `CD123` (`0.635`). `diagnosis.md` offers **zero mechanism for `HLA-DR`** (which spans `B`, `Mono`, `pDC`, activated `T`).
- **`CosineResMLPHead` threatens continuous marker `r`:** `std(L_B) = 0.935` (`diagnosis.md:18`) reflects `31.6%` Draw-0 label contradiction forcing high entropy, not just linear weight decay. If `CosineResMLPHead` normalizes the shared latent `h` itself, radial norm `||h||` (encoding expression intensity for `CD16`, `CD14`, `HLA-DR`, `CD123`) degrades.
- **Autofluorescence decorrelation risks real NK cues:** `predicted_autofl` (`diagnosis.md:20`) is a model prediction correlated with cell size/granularity (LGL NK cells genuinely have higher granule/NADH autofluorescence than resting T cells). Penalizing `corr(L_NK, predicted_autofl)` on negatives does not fix Draw-1 illumination shifts on positives and may erase true NK granularity.
- **`dual_zoom=2` starves `CD123`:** Focusing on central `64x64` crops risks collapsing rare `CD123+` (`Baso/pDC`) and large myeloid markers (`N154`/`N155` showed `CD123` is acutely sensitive to spatial/batch changes).

### D. Loss & External Packs
- **Minibatch starvation in `within_slide_pairwise_auc_loss` (`bsccm/lineage.py:137-153`):** On single-stain minibatches, `B` (`~2%`) often has `0–1` positives (`if len(sp) == 0: continue`), making the loss sporadic, shift-invariant (zero threshold calibration), and dominated by ~80% myeloid negatives.
- **Cross-corpus `T vs NK` label contradiction:** `_ifc_5lin_matrix` (`bsccm/lineage.py:72-80`) assigns `CD3+ CD56+` (NKT) to `T` and requires `~CD3` for `NK`, whereas BSCCM `single:CD56` assigns `CD3+ CD56+` to `NK=1`. Joint training directly conflicts on `T` vs `NK`.
- **Shift-invariant `masked_ext_lineage_ce` (`bsccm/ext_lineage.py:174-187`):** `lymphomnist` (`active_cols=(0,1)`) gives **zero gradient** relative to `L_NK` or `L_Neut`, while `bbbc045` (`(0,1,3,4)`) gives **zero gradient** to `L_NK`/`L_Baso`. Combined with dataset-specific ConvNeXt stems and global `chan_scale` division (`ext_lineage.py:155`), purified `T/B` features can push `L_T`/`L_B` arbitrarily above `L_NK` without aligning `h`.

### E. Evaluation Metrics & Confusion Matrix
- **Eval against corrupted `global_v10`:** Because `66.7%` (`b10`, `n=9`) and `50.0%` (`b01`, `n=4`) of `split-2` `ONLY_GLOB` `B` cells are neutrophils (`diagnosis.md:14`), evaluating against `global_v10` penalizes an accurate `B` classifier! Conversely, evaluating only `BOTH(g&w)` cherry-picks bright cells.
- **Small-`n` illusion on `split-2`:** `b10` `NK -> T` `41.2%` is `14 / 34` cells (`SE ~ 8.4%`), and `ONLY_GLOB` `b01` is `n=4`; single-digit cell flips look like large percentage swings.

---

## 2. Pre-Mortem: "Three months later we still failed to separate T/B/NK and lift BSCCM alignment — why?"
1. **We fixed `T/B/NK` on `BOTH(g&w)` and external packs (`S-BIAD452`, `LymphoMNIST`), while BSCCM `min8` stagnated at `~0.44`:** Discrete `B` recall rose on clean cells, but uncalibrated FOV offsets across the 97% negatives on `single:CD19`/`single:CD56` kept continuous Pearson `r` capped, and `HLA-DR` (`~0.51`) remained untouched.
2. **`dual_zoom=2` + `CosineResMLPHead` traded `CD123`/`HLA-DR` for `B` recall:** Central `64x64` zoom and hyperspherical feature pressure lifted `B` `bal_raw` slightly while silently dropping `CD123` (`-0.05` to `-0.10`), locking `min8` below `0.4478`.
3. **NKT conflict & stem shortcuts:** `S-BIAD452` (`NK = ~CD3`) fought BSCCM (`NK = CD56+`), while `LymphoMNIST` `(0,1)` `masked_ext_lineage_ce` let dedicated stems memorize purified brightfield contrast instead of aligning `T/B` against `NK/Neutro`.

---

## 3. Concrete Non-Declined Proposals

### Proposal 1: Source-Draw Within-FOV Residualized Targets & Relabeled Gates (No `FOVBatchSampler`)
- **Mechanism:** Strictly on source-draw `tr` FOVs (`n >= K` cells), subtract a robust cross-fitted per-FOV negative-cell median (bottom 50% / non-positive cells) from continuous `CD19`, `CD56`, `CD123`, and `HLA-DR` training targets, and **relabel** `ONLY_GLOB` `CD19` FOV-spike cells as `y_B = 0` (hard neutrophil negatives) rather than masking them out. Keep standard random batch sampling (zero `--fov-batch`, avoiding `K062/K064/K081` `CD123` collapse; zero test-draw touching, respecting `K048`).
- **Why it moves the bottleneck:** Directly removes the FOV pedestal variance that corrupts Pearson `r` on the 97% `CD19`/`CD56` negatives and stops `31.6%` Draw-0 neutrophil contamination from flattening `L_B`—without starving `CD123+` batch diversity.
- **Expected gain:** `+0.03–0.06` on `CD19`/`CD56` `r` (`min8`), `+10–20 pp` `B` recall.
- **Cheapest falsifier + GPU-h:** 1-seed 2-fold (`b10`, `b01`) fine-tune from `N157` (`~4–6 GPU-h`). Falsified if `CD19`/`CD56` `min8` moves `<= +0.01` or `BOTH(g&w)` `B` AP drops.
- **Build cost:** Low (~0.5 day).

### Proposal 2: `Cleanet A8` + `S-BIAD452` Cross-Cohort Joint-Marker Teacher & NKT-Harmonized Softmax
- **Mechanism:** Enable `Cleanet A8` 5-lineage supervision (`diagnosis.md:25`) and train a **learned cross-cohort joint-marker covariance head** (`Cleanet A8` + `S-BIAD452`) to supply soft multi-marker targets (`HLA-DR`, `CD3`, `CD16`, `CD19`, `CD56`) on BSCCM single-stain cells (permitted under `declined.md` rule 3: learned external priors, not hand-coded rules). Harmonize `T` vs `NK` across corpora by splitting/masking `CD3+ CD56+` NKT or training a shared calibrated 6-way softmax where `lymphomnist` `(0,1)` is removed from `logits_6` (moved to an auxiliary head or dropped) so uncalibrated `(T, B)` shifts stop distorting `L_NK`/`L_Neut`.
- **Why it moves the bottleneck:** Resolves the BSCCM vs `S-BIAD452` NKT contradiction, enforces cross-lineage competition on BSCCM single-stain slides, and transfers multi-marker `HLA-DR` covariance (`B`/`Mono`/`pDC` vs `T`/`Neutro`) that single-stain BSCCM lacks.
- **Expected gain:** `+0.03–0.05` on `HLA-DR` and `CD56`/`CD19` `min8`; `+0.05–0.08` `T/B/NK` `bal3`.
- **Cheapest falsifier + GPU-h:** 1-seed `N156` ablation adding `Cleanet A8` 5-lineage CE + `CD3+CD56+`-excluded `CD56` loss + detaching `lymphomnist` from `logits_6` (`~6–8 GPU-h`). Falsified if `b01/b10` `T vs NK` AUROC and `HLA-DR`/`CD56` `r` do not beat `N157` (`0.4400`).
- **Build cost:** Medium (~1–1.5 days).

### Proposal 3: Inductive Outer-Ring Pedestal Subtraction + Norm-Preserving Cosine Head + Feature-Map ROI Pooling
- **Mechanism:** (a) Subtract each single image's outer-annulus (`r > R_cell`) per-channel background pedestal at input (strictly per-cell inductive, zero batch/test-slide stats). (b) Apply cosine weight normalization **only inside `lin`** (`cos(w_c, LN(h)) * s_c`) while keeping raw `h` unnormalized for `mk` regression. (c) Replace `dual_zoom=2` with **multi-scale ROI pooling of the central `50%` tokens** from the existing `224px` feature map concatenated with global pooled tokens.
- **Why it moves the bottleneck:** Attacks `b01` `T -> NK` illumination/autofl drift at the image physics level without suppressing LGL granularity, fixes `std(L_B)` collapse without harming `||h||` for `CD123`/`HLA-DR`, and adds nuclear chromatin resolution without dropping `CD123` surround context.
- **Expected gain:** `+0.02–0.04` `min8` (`CD123` preserved), `+10–15 pp` `b01 T` recall.
- **Cheapest falsifier + GPU-h:** 1-seed `b01`/`b10` ablation comparing outer-ring subtraction + decoupled cosine `lin` + center-ROI pooling vs `N157` (`~6 GPU-h`). Falsified if `b01 T -> NK` drops `< 5 pp` or `CD123 r` drops `> 0.015`.
- **Build cost:** Low-medium (~1 day).

### Proposal 4: De-Contaminated `split-2` Audit & Stop-Gradient Queue Lymphocyte-Hard Pairwise Ranking
- **Mechanism:** (a) Audit `split-2` immediately by separating `CD16+ CD56+` NK cells from the `grp:CD16` neutrophil mask, flagging `ONLY_GLOB` eval artifacts, and reporting bootstrap CIs on `n=34` `b10` NK. (b) Replace minibatch `within_slide_pairwise_auc_loss` with a **stop-gradient FIFO queue (`K=256–512` per slide)** weighted toward high-lymphocyte-probability negatives (`T/B/NK` lookalikes), applied to both `lin` and `CD19`/`CD56` continuous residuals.
- **Why it moves the bottleneck:** Prevents chasing corrupted `global_v10` eval artifacts and fixes `B`/`NK` minibatch sparsity in `within_slide_pairwise_auc_loss` without `FOVBatchSampler`.
- **Expected gain:** Immediate eval clarity; `+0.02–0.04` `within-Lymph` AP and `+0.015–0.03` `CD19`/`CD56` `r`.
- **Cheapest falsifier + GPU-h:** `split-2` audit `< 0.2 GPU-h` (cached preds); FIFO queue ablation on 1-seed `~3–4 GPU-h`. Falsified if FIFO hard-negative ranking fails to beat minibatch `within_slide_pairwise_auc_loss` on `within-Lymph` AP and `CD19/CD56 r`.
- **Build cost:** Low (~0.5 day).
