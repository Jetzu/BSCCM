# N141 Adversarial Diagnosis Red-Team
*(Codex CLI unavailable on JURECA; executed directly against on-disk CSVs, logs, `eval_preds.npz`, `targets_v5cx_v10.npz`, `cleanet_pack`, and `sbiad452_pack` via `python3 -I`.)*

---

## 1. Attack on `diagnosis.md` Claim #1: Why `bal_acc6 = 0.662` vs `pair_mean = 0.921` in N140

`diagnosis.md` claims `bal_acc6 = 0.6623` (`n140a_ens3 [reg+lin]`; `n140a_ens3 [lin] = 0.6535`) lags `pair_mean = 0.9212` primarily because of **unidentifiable 1-vs-rest focal calibration under partial 1-of-6 supervision**, and proposes complementary-label softmax `-log(1 - q_k)` + Bayes prior decoding `q_c / pi_c^alpha` (`N142`). On-disk verification falsifies this as the primary cause:

### 1A. Even an ORACLE per-class bias optimizer on test labels barely moves `bal_acc6`, and `N140` does NOT beat `N137-A`
Running `python3 -I` coordinate ascent over 6 additive class offsets (`argmax_c (S_c + b_c)`) directly on `eval_preds.npz` (`n140a_ens3`, `n140b_ens3`, `n137a_ens3`):

| Model / Head | `z-score` (N140 scorer) `b10 / b01 / mean` | `sigmoid` | `softmax / pi_tr` | **Test ORACLE bias (`Z` / `raw`)** |
| --- | --- | --- | --- | --- |
| `n140a_ens3 [lin]` | `0.6973 / 0.6097 / 0.6535` | `0.6277 / 0.5705` | `0.6798 / 0.6115 (0.6457)` | `0.7237 / 0.6518 (0.6878)` / **`0.6896`** |
| `n140b_ens3 [lin]` | `0.7016 / 0.6056 / 0.6536` | `0.6036 / 0.5565` | `0.6664 / 0.6149 (0.6406)` | `0.7279 / 0.6365 (0.6822)` / **`0.6837`** |
| `n140a_ens3 [reg]` | `0.6943 / 0.6181 / 0.6562` | — | — | `0.7058 / 0.6516 (0.6787)` / **`0.6857`** |
| **`n137a_ens3 [reg]`** | `0.6966 / 0.6081 / 0.6523` | — | — | `0.7095 / 0.6279 (0.6687)` / **`0.6908`** |

- Prior-dividing `sigmoid(L) / pi_tr^0.5` actually drops `n140a_ens3 [lin]` to `0.6049` (`b01 = 0.5085`), and `softmax(L) / pi_tr` (`0.6457`) is worse than `z-score` (`0.6535`).
- Even with **oracle test-set bias tuning**, `n140a_ens3 [lin]` reaches only `0.6896` — **slightly below `n137a_ens3 [reg]` (`0.6908`)**, which had no lineage head at all. Calibration accounts for only ~`+0.036` (`0.6535 -> 0.6896`), leaving **~90% of the gap to `1.0`** untouched.

### 1B. Scorer artifacts: transductive `Z`-scoring + `b01` `CD3` left-censoring bug + 10-cell `b01` `CD19` tail
1. **Transductive test-batch `Z`-scoring (`BSCCM_score_n140_cc.py:151`):** `Z = (S - S.mean(0)) / (S.std(0) + 1e-9)` computes mean/std across all test cells `G` (non-inductive) and equalizes variance across `1.6–2.8%` `Baso/pDC` vs `50–60%` `Neutro`. That artificially inflates rare-class z-scores and drops `b01 rec_Neutro` from `0.8765` (raw) to `0.7536` (`Z`) and `rec_Mono` from `0.9231` to `0.8498` in `n140a_ens3 [lin]`.
2. **Severe `b10` vs `b01` asymmetry driven by a `b01` `CD3` gating bug:** Every model drops ~`0.08–0.11` on `bal6_b01` vs `bal6_b10` (`E14-wcls0`: `0.7038` vs `0.5886`; `n140a_ens3 [lin]`: `0.6973` vs `0.6097`). Inspecting `Y[G, single:CD3]` reveals:
   - In `b10`, `CD3` has GMM means `[-0.31, 2.51]`, `thr = 0.666`, `n_pos = 89/629 (14.15%)`, and **`89/89` (100%)** are predicted Lymphocytes (`P_lgm = [89, 0, 0]` via `n137a_ens3`).
   - In `b01`, `Y[:, single:CD3]` is **left-censored** (`>=35%` clamped at `-0.463`, median `-0.428`). `GaussianMixture(2)` pins its lower component to the `-0.46` spike (means `[-0.42, 1.22]`) and sets `thr = -0.143` (`mad_thr = -0.274` also fails), labeling **`692/2968 (23.32%)`** as `T`!
   - In the bug band `Y_CD3 in (-0.143, 0.300]`: **`172/224` (76.8%)** are predicted Granulocytes (121) or Monocytes (51) by `n137a_ens3` (`P_lgm = [52, 121, 51]`). Above `0.300` (`468/2968 = 15.77%`), **`462/468` (98.7%)** are predicted Lymphocytes (`[462, 3, 3]`)!
   - Fixing only `b01 CD3 > 0.30` lifts `b01`: `n137a_ens3 [reg]` jumps `rec_T 0.4306 -> 0.6197`, `bal6_b01 0.6081 -> 0.6396`, `pair_mean_b01 0.8975 -> 0.9152`; `n140a_ens3 [reg]` reaches `0.6507`, beating `n140a_ens3 [lin]` (`0.6392`, `pair_mean_b01 = 0.9146`).
3. **`b01` `B (CD19)` is a 10-cell noise tail:** In `b01`, `CD19` GMM fails (`means = [-0.03, 0.02]`), so `3*MAD` (`0.659`) selects **only `10/722` (`1.39%`)** cells, of which `4/10` are predicted Granulocytes (2) or Monocytes (2) (`B -> Neutro = 0.1769 = 0.5*(6/39 + 2/10)` is identical across `n137a`, `n140a`, `n140b`!). Equal `1/6` weighting gives 10 noisy cells huge leverage (`±0.017` per cell in `b01`).

### 1C. Complementary-label softmax `-log(1 - q_k)` violates biology: the 6 gates are NEITHER exhaustive NOR mutually exclusive
`diagnosis.md:17-23` asserts `Y_k = 0` means `y in {1..6} \ {k}` (`P(Y!=k|x) = 1 - q_k`, `sum_{c=1}^6 q_c = 1`). On-disk data refutes both assumptions:
1. **Prevalences in `b01` sum to `103.78%` (`>100%`)** (`0.2332+0.0139+0.0530+0.1259+0.5953+0.0165`), while `source_tr` (`94.52%`) and `b10` (`91.13%`) miss `5.5–8.9%` of cells (eosinophils `Siglec8+CD15+ = 0.66%` and 5-lineage double-negatives `5.50%` in `S-BIAD452`).
2. **True biological multi-marker overlap:**
   - **`CD56+` vs `CD3+` (NKT):** In `S-BIAD452`, **`39.48%` of `CD56+` cells are `CD3+`** and `9.78%` are `CD14+` (`6.33%` of all cells are multi-positive). In BSCCM, `NK -> T` is `18.6–24.2%` across all models. Worse, `bsccm/lineage.py:85` excluded `CD3+CD56+` from `S-BIAD452` NK labels while BSCCM `CD56` slides retain them, explaining why `N140-B` dropped `T_vs_B` (`0.840 -> 0.831`) and `rec_T` (`0.611 -> 0.587`).
   - **`CD16+` includes `CD16+ NK` and monocytes:** Across all models, `Neutro (CD16+) -> NK` is `7.3–9.0%` (`P_lgm` predicts `46/504` in `b10` and `195/1733` in `b01` of `CD16+` cells as Lymphocytes).
   - **`CD123+` spans pDCs, Basophils, and Monocytes:** On BSCCM, `P_lgm` splits `CD123+` cells into `[5, 24, 21]` (`b10`) and `[6, 13, 30]` (`b01`, **61% monocytes**!), matching `Baso/pDC -> Mono = 21.2–38.8%` and `Baso/pDC -> Neutro = 10.2–19.1%`.
3. **`pair_mean` hides `b01` degradation and `B`-cell regression in N140:**
   - Splitting `BSCCM_n140_pairs.csv` by direction shows `n140a_ens3 [lin]` gained `+0.0243` ONLY on `b10` (`0.9262 -> 0.9505`), while **`b01 pair_mean` DROPPED (`0.8975 -> 0.8920`, tied with `E14-wcls0`)**!
   - Even on the dedicated `lin` head (`n140a_ens3 [lin]` vs `n137a_ens3`), **`own_B` dropped `0.8419 -> 0.7845`**, **`T_vs_B` dropped `0.8941 -> 0.8399` (`b01: 0.8254 -> 0.7236`, `-0.102`)**, and **`b01 B_vs_Mono` dropped `0.9612 -> 0.8410` (`-0.120`)**! Thus `lin_reg_auc_mult = 0.0` will protect `reg` (`CD19`), NOT fix `lin`'s rare-positive overfitting (`pos_weight=20` + focal loss on `~1` B cell/batch).

---

## 2. Attack on `diagnosis.md` Claim #2: Dense Distillation (`N143`) & Shared-Latent Ceilings

`diagnosis.md:26-27,31` overstates dense distillation (`N143` / `F2`) and omits falsifying evidence already on disk:

1. **Prior `v10` distillation already falsified large single-student gains (`N099` / `N108`):** Contrary to `diagnosis.md:27` (`"N040/N099 used ResNet50 on v5"`), `N108` (`n108_scores.csv`, `n108_ensemble_boot.csv`) already distilled `E8` on **`v10`** into **`ConvNeXt-Small` (`cnxs student`)** as well as `ResNet50`: `cnxs student` reached `GOAL = 0.6807` (trailing `E8` `0.6967` by `-0.0160`) and `E8 + cnxs student` gained `+0.00068` (`95% CI [-0.00011, +0.00162]`, zero).
2. **`n137a` is already within `0.006` of `E14-wcls0`, and `E14-wcls0` is poisoned on `CD19` + in-sample:**
   - `n137a_s0` (`mean8 0.6708, GOAL 0.6989`) trails `E14-wcls0` (`0.6766 / 0.7070`) by only `0.0058 / 0.0081`.
   - `E14-wcls0` itself scores `min8 = 0.3908` (`CD19`, dragged `-0.0287` below `Plain-5`'s `0.4195` by `tpfov`/`cytoland`). Distilling an in-sample `E14-wcls0` teacher (`K033` FOV-noise memorization without `--holdout-split` OOF) into one student cannot cross `0.411` or approach `0.80` (`E14-wcls0`: `HLA-DR .498, CD56 .546, CD123 .645, CD45 .785, CD3 .798`). Comparing a *3-seed ensemble* of students in `F2` also violates the single-encoder test.
3. **`N129` `b01` interim runs on disk falsify multi-corpus SSL decorrelation:** Scoring all 6 completed `b01` `N129` runs in `/p/scratch/hai_1421/bsccm/runs/n129_*_b01/eval_preds.npz` against `E14-wcls0`:
   - `n129_cnxb_mc200_plain_s0`: `GOAL=0.6822, min8=0.4001, mean8=0.6607, resid_E14=0.9342`
   - `n129_cnxb_mc200_reg_s0/s1`: `GOAL=0.6895/0.6870, CD19=0.3919/0.4187, CD123=0.6611/0.5939, resid_E14=0.9620/0.9642` (notice `diagnosis.md:11` cherry-picked `s0` `0.6611` over `s1` `0.5939`, `0.067` seed swing!)
   - `n129_cnxl_mc150_reg_s0/s1`: `GOAL=0.6860/0.6757, CD19=0.4410/0.4300, CD123=0.5851/0.4922, resid_E14=0.9687/0.9669`
   - `n129_ens4_reg`: `GOAL=0.6921, mean8=0.6727, min8=0.4370, resid_E14=0.9761` — **worse than both `E14-wcls0` (`0.7012 / 0.6829`) and `n137a_ens3` (`0.6949 / 0.6765`)**, and fails `N129`'s `< 0.85` decorrelation gate (`>= 0.88` kill!). Adding `n129_ens4` to `Plain-5` lifts `b01 mean8` by only `+0.0014` (`0.6842 -> 0.6856`) while dropping `HLA-DR` (`0.4637 -> 0.4609`).
4. **`S-BIAD452` (`N128`) directly falsifies the "1-of-8 sparsity causes <0.80" claim:** In `BSCCM_n128_1a_ladder_per_marker.csv` (274k cells, 100% dense jointly-measured labels, zero FOV background noise), even **in-session** `CD56` reaches only `0.759` (`sample1_early`) / `0.645` (`sample2_early`) (`<0.80`), and **cross-donor** (`r_other_donor`) collapses to `macro_r = 0.540 / 0.451` (`CD19 = 0.283 / 0.295`, `CD56 = 0.428 / 0.455`, `CD3 = 0.582 / 0.685`, `CD14 = 0.626 / 0.366`, `CD45 = 0.726 / 0.741`). Thus a shared LF encoder fails `r >= 0.80` cross-donor even with perfect dense multi-marker labels.

---

## 3. Simpler Explanation & Where Metrics Mislead

- **Simpler explanation for `N134–N140`:** Inductive label-free single-cell marker regression has hit a **biophysical morphology + donor/batch-shift ceiling** at `mean8 ~ 0.67–0.68`, `min8 ~ 0.41–0.43` (`S-BIAD452` cross-donor `macro_r = 0.45–0.54` and `N129` `b01 mean8 = 0.673` independently confirm this). Removing training-time bugs (`N130` `--w-cls 0`, `N137-A` `DropPath+EMA+rad=2`) recovered small overfitting losses (`+0.016 HLA-DR`), while every added constraint (`FOVBatchSampler`, `rad=12`, Cleanet coexp, 1-of-6 AUC on `reg`) broke sparse tails (`CD19`, `CD123`).
- **Where `pair_mean` & `oracle` mislead:** `pair_mean` averages 15 binary AUROCs dominated by coarse Gran/Mono/Lymph separations (`0.96–0.99`), hides `N140`'s `b01` drop (`0.8920` vs `0.8975`) and `b01 T_vs_B` crash (`-0.102`), and ignores multi-positive biology. Meanwhile `N126` `r_max` (`0.749 / 0.763`) assumes `Cov(signal, null)=0` (violated: `r(E14, null) = +0.316/+0.254` on `CD56`), and `bal_acc6` oracle bias (`0.690` vs `0.691`) shows `N140` gained zero 6-way boundary advantage over `N137-A`.

---

## 4. Concrete Alternatives & Falsifiers

1. **Falsifier A — Measurement, Gate & Cross-Donor Audit (`0 GPU-h`):**
   - Fix `b01 CD3` left-censoring (`> 0.30` or source-fit uncensored GMM on `Y > min + eps`), remove transductive test-batch `Z`-scoring, and replace forced 1-of-6 `bal_acc6` with **strictly inductive source-calibrated multi-label PR-AUC/AUROC** alongside `S-BIAD452` LODO & `Cleanet` cross-donor `r` (evaluating `N129`/`N137`/`N140` checkpoints on `S-BIAD452` / `Cleanet`).
   - *Kill:* If `b01 CD3` fix leaves `n137a_ens3 >= n140a_ens3` and `S-BIAD452` LODO stays `< 0.60` `macro_r`, stop claiming 6-lineage classification or distillation breakthroughs on BSCCM gates alone.

2. **Falsifier B — Multi-Label Calibrated Head (`--lin-reg-auc-mult 0.0`) vs 7-Class Complementary Softmax (`~2.5 GPU-h`, 3 seeds x 2 dirs x 2 arms on `ConvNeXt-B400`):**
   - Test `N142`'s complementary softmax `-log(1 - q_k)` **with an explicit 7th `Other/Eos` sink or vs decoupled multi-label focal + temperature-scaled `sigmoid` (`--lin-reg-auc-mult 0.0`)**, evaluated on fixed uncensored gates (`b01 CD3 > 0.30`) with strictly inductive source-fitted thresholds.
   - *Kill:* If neither beats `n137a_ens3` on fixed-gate `bal_acc6` (`0.6396` `b01`, `0.668` mean) AND `b01 pair_mean` (`0.9152`) while keeping `min8 >= 0.407` and `T_vs_B >= 0.894`, retire 6-lineage head tuning.

3. **Falsifier C — Strict Source-OOF `Plain-5` Distillation (NOT `E14-wcls0`) + `S-BIAD452` LODO Regularization (`~3.0 GPU-h`):**
   - Only run `N143` if the teacher is **3-fold `--holdout-split` OOF `Plain-5`/`N137-A`** (excluding `tpfov`/`cytoland` that drag `CD19` to `0.391` and avoiding in-sample FOV memorization), evaluated on **single-seed** `ConvNeXt-B400` students (`n=3` mean, NOT `ens3`), paired with testing whether `N137-A` regularization (`DropPath 0.3, rad=2, CORAL`) closes `S-BIAD452` LODO's `0.92 -> 0.54` cross-donor gap.
   - *Kill:* If single-seed student fails to beat `n137a_s0` (`mean8 0.6708`, `min8 0.407` 3-seed) AND `S-BIAD452` LODO stays `< 0.60`, dense supervision is falsified as the bottleneck.

4. **Goal Escalation to User (`0 GPU-h`):**
   - Present the converged ceiling (`N126` `r_max <= 0.749/0.763`, `S-BIAD452` cross-donor `CD19 0.28–0.30, CD56 0.43–0.46`, `N129` `resid_r 0.96–0.98`, 5-attempt plateau) and ask whether to pivot the primary metric to **cross-donor jointly-measured alignment (`S-BIAD452` + `Cleanet`)** or relax `CD19`/`CD56` `>= 0.80` on BSCCM `v10`.
