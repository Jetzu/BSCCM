# N152 Diagnosis Red-Team Audit

Verified first-hand via `python3 -I` against `BSCCM_n152_diag_cc.py`, `BSCCM_n152_{led_weights,head_mismatch,ensemble_sweep}.csv`, `BSCCM_n151_scores.csv`, `bsccm/{encoders,data,cytoland,lineage}.py`, `scripts/train_lf.py`, and `/p/scratch/hai_1421/bsccm/runs/*/{eval_preds.npz,ckpt.pt,result.json}`.

---

## 1. Where `BSCCM_n152_diag_cc.py` Misleads (Leakage & Bugs)

1. **`fuse_reg_lin` (`0.6869` `bal_raw`) is almost entirely transductive `z_col(P)` leakage, NOT logit-scale alignment:**
   - `BSCCM_n152_diag_cc.py:213-214,219-220,232,243` applies `z_col = (a - a.mean(0)) / (a.std(0) + 1e-9)` and `z_glob` **per test draw `d in ("b10", "b01")`** over eval cells `G[d]`.
   - `diagnosis.md:10` attributes the `+1.2 pp` `bal_raw` jump (`0.6869`, `N148+SBL, w_vit=0.35, fuse_reg_lin`) to fixing `SBL`'s logit spread (`L_std = 3.81` vs `3.00`) + `reg/lin` fusion. Directly ablating on `eval_preds.npz` refutes this:
     - **Before adding any ViT (`w_vit=0.0`):** `N148` alone jumps `0.6704 -> 0.6794` (`+0.90 pp`) under `fuse_reg_lin` (`BSCCM_n152_ensemble_sweep.csv:2,4`), accounting for **>54%** of the total `0.6704 -> 0.6869` gain.
     - **Logit scale equalization alone fails:** At `w_vit=0.35`, `zcol_L` only reaches `bal_raw = 0.6737` (below `N142-A` `0.6747`, and drops `macro_prauc` `0.6910 -> 0.6886`); non-centered fixed temperature scaling (`L_N148/3.00`, `L_SBL/3.81`, zero test leakage) **drops** `bal_raw` to `0.6635` (`b01 = 0.6383`, below `raw_L` `0.6675`).
     - **`z_col(P)` alone drives the jump:** `reg_only (z_col(P))` with **zero `lin` head** achieves `bal_raw = 0.6826` (`b10 = 0.7052`, `b01 = 0.6601`). Why? `P[:, LIN_COLS]` shifts sharply across draws (`N148 Mono mean`: `+0.119` `b10` vs `-0.092` `b01`; `Neutro`: `+0.158` vs `+0.292`; `CD19 std`: `0.276` vs `0.229`). Test-draw `z_col` erases cross-draw shift using eval population moments.
     - **Strictly inductive replacement collapses the gain:** Standardizing `P[:, LIN_COLS]` by **source-draw `Y[tr]` mean/std** (`fuse_srcY_normP`, w=3:1 matching `diag_cc`'s `L:z_col(P)` variance ratio) drops `N148+SBL (w_vit=0.35)` from `0.6869` to **`0.6709`** (`b10=0.6936, b01=0.6481`; `B` recall `0.483 -> 0.421`, `NK` recall `0.684 -> 0.625`) — **flat vs `N148 raw_L` (`0.6704`) and below `N142-A` (`0.6747`)** (only `macro_prauc` edges up to `0.6957` vs `Calib-All` `0.6947`).
2. **Post-hoc `w_vit = 0.35` (`min8 = 0.4402`) rests on 10 `b01` `CD19+` cells:** Sweeping `w_vit` on eval `G` lifts `min8` by `+0.0019` over `50/50` (`0.4383`, `0.11 x noise`, still `< 0.4478`), while actually **hurting** `b10 CD19` (`0.4096 -> 0.4081`); the entire gain is `b01 CD19` (`0.4574 -> 0.4723`) on `n = 10/722` (`1.39%`) gated `B` cells.
3. **Diagnostic script bugs & misstated stats:**
   - `BSCCM_n152_diag_cc.py:89-90` matches `"LED"`/`"DF_90"` against integer `CH = [0..22]` (`train_lf.py:1582`), leaving `bf_mean` and `df_hi_mean` completely `NaN` in `BSCCM_n152_led_weights.csv:2-13`.
   - `BSCCM_n152_diag_cc.py:174-175` computes `macro_prec` per-draw then averages (`0.6783` on `n148_cnxb`), inflating `+0.0034` vs `BSCCM_score_n151_cc.py:254-256` (`0.6749`, which averages `cm_norm` first).
   - `BSCCM_n152_diag_cc.py:243` uses unnormalized weights (`0.6+0.4+0.25+0.25=1.5`) mixing unscaled `L` (`std ~2.6`) with `0.25*z_glob(ViTL-2)` (`std 0.25`), degrading `P5+Calib+ViTL` `macro_prec` (`0.6909 -> 0.6740`).
   - `diagnosis.md:6` claims "`19%` of misclassified `B -> Neutro` cells come from 5 FOVs." Actually (`n148_cnxb_ens3`), `b10` has `7/39` `B -> Neutro` across `4` FOVs and `b01` has `2/10` in `1` FOV: `0.5*(7/39 + 2/10) = 19.0%` is the **total `B -> Neutro` confusion rate** (`BSCCM_n151_confusion.csv:12`), and **100%** of those `9` cells sit in those `5` FOVs.

---

## 2. Simpler Explanation & Factual Contradictions in Claim #2

Two concrete factual errors in `diagnosis.md:8,18`:
1. **`SuperBloom-L` does NOT use `[CLS]`-only pooling:** `superbloom_l` (`timm` `Eva`, `vit_large_patch16_dinov3`) has `num_prefix_tokens=5`, **`global_pool='avg'`** (`Eva.forward_head` -> `global_pool_nlc(..., pool_type='avg')`). It **already mean-pools all 196 patch tokens** (excluding `[CLS]` + 4 register tokens). Only `DinoBloom-B/L` (`VisionTransformer`) use `global_pool='token'` (`[CLS]`). Proposing `CLS + Mean-Patch` to fix `SuperBloom-L` diagnoses the wrong pooling mechanism.
2. **`w_cv = 0.080–0.121` vs `Cytoland 0.340` is a `122x` weight-norm scaling artifact, and high stem LR already failed in `N053`:**
   - `bsccm/encoders.py:76,144-147` initializes `LEDGate.g = 1` and `patch_embed.proj.weight` (`(1024, 24, 16, 16)`) via `adapt_input_conv` (`3/24` RGB scaling) -> **`init_proj_mean = 1.6012`** on `SuperBloom-L` (`0.4794` on `DinoBloom-L`) vs **`0.0131`** (`(96, 24, 2, 2)`, `1/24` 1-ch scaling) on `Cytoland` (`bsccm/cytoland.py:27`) — a **`122x` norm denominator ratio**. Under AdamW (`lr = 5e-5`), similar coordinate updates yield `w_cv = 0.08–0.12` on `SBL` (`w_mean = 1.83–2.06`) vs `0.21–0.34` on `Cytoland` (`w_mean = 0.043–0.045`).
   - **Channel ranking is already learned:** `n151_sbl_s0_{b10,b01}` both rank `(17: DF_90, 16: DF_85, 22: LED119)` as top-3 (`DF_90 = 3.097/2.389`), identical to `n053_cytoland_b10`, while `gate.g` barely moves (`[0.962, 1.001]`, `gate_cv = 0.005–0.007`).
   - **Higher `w_cv` does NOT predict higher score:** `DinoBloom-L` has **2x** `SBL b01`'s `w_cv` (`0.156–0.162` vs `0.080`) yet scores **worse** (`min8 0.3814` vs `0.4127`, `mean8 0.6503` vs `0.6560`). Conversely, `SBL b01` (`w_cv=0.080`) **beat** `N148 ConvNeXt-L/B` on `CD19` (`0.4479` vs `0.4458/0.4468`).
   - **Higher stem LR overfits `LED119`/batch illumination:** `LED[22]` is `LED119` (`bsccm/data.py:9`), whose brightness shifts between batches (`K049`), and is already #3 in `SBL`. In `N053` (`N053` item:57-58), raising `enc-lr-mult` `0.1 -> 1.0` (`n053_cytoland_lr1`) blew up `w_mean` `6.4x` (`0.0427 -> 0.2736`), spiked `w_cv` (`0.340 -> 0.424`, `b01 0.261 -> 0.502`), and **dropped single GOAL `-0.0207` (`0.6671 -> 0.6464`)** and ensemble (`0.6862 -> 0.6810`).

**Simpler explanation fitting `N146–N151`:**
- BSCCM `min8` (`0.41–0.44`) is capped by `CD19` FOV/null noise (`K054`/`K049`; `b01` `n=10`) plus asymmetric `b0to1` sample size (`127,946` vs `269,283` cells in `b1to0`), where `SBL`/`DBL` lost `-0.08..-0.14` on `b01 CD123` (`0.5242`/`0.5047`) with `DropPath=0.1` and zero slide/spatial regularization.
- `SBL`'s weak `lin` head (`macro_prauc 0.6528` vs `N148 0.6931`; `ap_B 0.3831` vs `0.4675`; `ap_Baso 0.2901` vs `0.4095`) reflects coarser `16x16` ViT tokenization (`14x14` grid vs `ConvNeXt` `32x32` pre-pool map) + under-regularized `bs=128` 8-epoch training (`--drop-path 0.1 --fft-mix 0 --slide-coral 0`), so unweighted 50/50 averaging simply diluted `N148`'s stronger `lin` head (`0.6704 -> 0.6668`).
- Multi-corpus supervised training (`N146`, `N149-S1`, `N151-sbl_mc`) improved clean external cohorts (`Cleanet 0.4759`, `Guck 72.6%`) while diluting BSCCM `CD19` (`0.3748`, `0.4012`, `0.3415`) due to instrument/stain-protocol mismatch.

---

## 3. Audit of `knob` / `module` / `paradigm` Scale Labels

- **`N146` (`paradigm`)**: Plausible (`paradigm`: multi-instrument 115-donor/session joint supervision across BSCCM + BBBC045 + Guck), though built on `N128` `ext_lineage` code.
- **`N148` (`module` -> actually `knob`)**: Zero new modules/losses; merely ran existing `N144` `ResMLPHead` + `N142-A` + `N137-A` flags across 4 existing SSL checkpoints and averaged them (cf. `N094`/`N110` = `knob`).
- **`N149` (`paradigm`)**: Justified (`DatasetAdapter` FiLM + 5-dataset unified training + Stage-2 adaptation).
- **`N150` (`module` -> actually `knob`)**: Zero new modules; applied existing `N142-A`/`N144` flags to existing `N053` `LFBackbone`s (`dinov3_b`, `dinobloom_b`, `cytoland`).
- **`N151` (`paradigm` -> inflated; `knob` for A/B, `module` at most for C)**: Arms A/B toggled 3 existing `--led-drop/fft-mix/slide-coral 0` flags (`knob`) and added 2 `timm` checkpoint loaders to `N053` `LFBackbone` (`module` at most, matching `N053` = `module`, `N110` = `knob`). Arm C reused `N149`'s exact multi-corpus `DatasetAdapter` loop with `make_ext_patch_embed`.
- **Proposed `N153` (`diagnosis.md:19`)**: **`knob`** (strictly source-draw linear/temperature calibration + weighted blending of saved `reg`/`lin` outputs).
- **Proposed `N154` (`diagnosis.md:18`)**: **`knob` / minor `module`** (optimizer stem LR + LLRD = `knob`; `CLS+avg` pooling tweak = minor `module`, noting `SBL` already uses `avg`).
- **Proposed `N155`**: **Absent from `diagnosis.md`** and `.agent-research/` — cannot be audited without specification.

---

## 4. Concrete Adversarial Checks & Alternative Hypotheses

1. **Zero-GPU Inductive Calibration & `N148` `reg+lin` Falsifier (`0 GPU-h`, CPU minutes)**
   - *Mechanism:* Evaluate `N148`, `N149-S2`, `N151-SBL`, and `Plain-5` under **strictly source-draw-fitted** affine/temperature + Ridge/logistic stacking (using source-draw `Y[tr]` stats and `--holdout-split` source-OOF logits/preds, zero `z_col`/`z_glob` on `G[d]`), and test whether `N148` alone vs `N148+SBL` gains anything inductively when `reg` (`P`) is fused with `L`.
   - *Why it moves the bottleneck:* Separates genuine cross-family complementarity from `diag_cc`'s `z_col` target-draw mean-shift erasure (`+1.6 pp` illusion).
   - *Expected gain:* `0.000–0.004` `bal_raw` over `N148 raw_L` (`0.6704`, as `fuse_srcY_normP` already dropped to `0.6709`); `macro_prauc` `~0.695–0.697` (`+0.002–0.004`).
   - *Cheapest falsifier:* `0 GPU-h` CPU script on saved `eval_preds.npz` + `n148`/`n151` source-OOF (`~1 GPU-h` only if `oof_preds.npz` is missing). *Build cost:* `~40` lines Python.

2. **Frozen Stem + Regularized ViT-L Control (`SBL` with `--drop-path 0.3 --slide-coral 0.02 --fft-mix 0.5` on BF/DPC only or `rad=2`, vs `10x` Stem LR + `LED119` Drop) (`~4 GPU-h`, 1 node)**
   - *Mechanism:* Directly pit `diagnosis.md`'s `10x stem LR` (`N154`) against the **opposite** hypothesis: that `SBL` fails on `b01 CD123` (`0.5242`) and `lin_apBaso` (`0.2901`) due to **source-draw overfitting / `LED119` batch shift** (`DropPath 0.1`, `--fft-mix 0.0 --slide-coral 0.0`). Test (a) `--drop-path 0.3 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02` (WITHOUT `--led-drop`, which caused `N150` collapse!) + `--drop-led LED119`, vs (b) `10x` stem LR on `SBL`.
   - *Why it moves the bottleneck:* `N150` conflated `--led-drop 0.2` (fatal without presence planes) with `--fft-mix 0.5 --slide-coral 0.02` (`N136/N137` cross-slide regularizers), and `SBL` already over-weights `LED119` (#3) while `N053` showed `enc-lr-mult=1.0` hurts `-0.0207`.
   - *Expected gain:* `+0.03–0.06` on `b01 CD123` (`0.524 -> 0.56–0.59`) and `+0.01–0.02` `SBL` `bal_raw`/`macro_prauc`; if `10x stem LR` hurts `b01` while `fft-mix+slide-coral` helps, `N154` is falsified.
   - *Cheapest falsifier:* `b0to1` only, `2` arms x `1` seed (`~2–4 GPU-h`). *Build cost:* `0` code lines (existing flags in `scripts/train_lf.py`).

3. **Multi-Scale Feature / Hybrid ConvNeXt-Stem + `SuperBloom-L` or High-Res `224px -> 448px` (`14x14 -> 28x28` tokens) + `Cleanet` Co-Expression Prior on `HLA-DR`/`CD123` (`~4–6 GPU-h`)**
   - *Mechanism:* Replace `SBL`'s coarse `16x16` RGB-adapted patch projection (`224/16 = 14x14` tokens, `~5.4` tokens across a `~41px` cell) with either (a) a frozen/low-LR `N129 ConvNeXt` stride-4 spatial stem feeding `SBL` blocks (`28x28` or `32x32` tokens), or (b) `img_size=384/448` (`24x24`–`28x28` tokens) paired with `N132` `--coexp-prior` (on `S-BIAD452`/`Cleanet` within-lymphocyte `HLA-DR`/`CD19` covariance, only tested previously on `Plain ConvNeXt`, never with `ResMLPHead` + `N148`!).
   - *Why it moves the bottleneck:* Attacks the genuine model-limited BSCCM targets (`HLA-DR` `0.499` vs `0.962` ceiling, `CD123` `0.654` vs `0.980` ceiling) and fine lymphocyte/granule discrimination (`B` vs `T`, `NK` vs `T`) lost by `16x16` patch blurring, without chasing `n=10` `b01 CD19` label noise.
   - *Expected gain:* `+0.015–0.030` `HLA-DR` and `+0.01–0.02` `Baso/pDC`/`B` AP on clean `S-BIAD452` LODO & BSCCM `b1to0`.
   - *Cheapest falsifier:* Probe `S-BIAD452` LODO (`sample0,1 -> sample2`, ~20 min/run) with `SuperBloom-L` at `img_size=448` (`28x28` tokens) vs `224` (`14x14` tokens) (`< 1.5 GPU-h`). *Build cost:* `~15` lines in `bsccm/encoders.py` (pass `img_size` + RoPE resize).

4. **Decoupled Dual-Benchmark / Label-Ceiling Reset (`0 GPU-h`, decision gate)**
   - *Mechanism:* Verify on `S-BIAD452` LODO (`sample2`) and `Cleanet A8` (`HD BM 2`) whether `N151 SBL` vs `N148 ConvNeXt` actually improves clean-label `CD19`/`CD56`/`HLA-DR` when BSCCM's `n=10` `b01` `CD19` gate and `K054` FOV-background ceiling are absent.
   - *Why it moves the bottleneck:* Stops burning GPU-h on BSCCM `CD19` (`r_max <= 0.749`, `cons ~0.42`, `b01 n=10`) when `diagnosis.md:20` itself notes `SBL` gained `+0.0592` on Cleanet (`0.4167 -> 0.4759`).
   - *Cheapest falsifier:* `0 GPU-h` re-score of `N148`/`N151` on `S-BIAD452` and `Cleanet` + user sign-off on `GOAL.md` re-scope.
