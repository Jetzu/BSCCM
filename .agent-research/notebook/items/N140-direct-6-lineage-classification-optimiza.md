# N140 · Direct 6-lineage classification optimization (masked focal + within-slide pairwise AUROC + S-BIAD452 5-lineage CE) on N137-A ConvNeXt-B400 (3 seeds)

type: exp · date: 2026-12-11 · status: done
goal_effect: flat · scale: paradigm · value: 0.3721
project: BSCCM

## Goal
Directly optimize 6-lineage classification (`T: CD3`, `B: CD19`, `NK: CD56`, `Mono: CD14`, `Neutro: CD16`, `Baso/pDC: CD123`) decoded from the shared 1024-d label-free latent (per user 2026-12-11 request) without harming continuous marker alignment (`min8`, `mean8`, `GOAL`), evaluated across 3 matched seeds (`b10` & `b01`) on top of the `N137-A` anti-overfit `ConvNeXt-B400` recipe.

## Plan
PRE-REGISTERED 2026-12-11 before any N140 code or GPU job (paradigm).

### Baseline (Verified on N097 6-Lineage Protocol, mean of `b10` & `b01`)
- `E14-wcls0`: `bal_acc6 = 0.6462` (`b10 .7038 / b01 .5886`), `own_mean = 0.9162`, `own_min = 0.8072 (B)`, `pair_mean = 0.9119`, `pair_min = 0.8338 (B vs Neutro)`, `T vs B = 0.8373`.
- `n137a_ens3` (3-seed anti-overfit ConvNeXt-B400): `bal_acc6 = 0.6523`, `own_mean = 0.9114`, `own_min = 0.8419 (B)`, `pair_mean = 0.9119`, `pair_min = 0.8331 (Neutro vs Baso/pDC)`, `T vs B = 0.8941`.
- Recall bottlenecks in `n137a_ens3` (`b10 / b01`): `Baso/pDC` `0.400 / 0.367`, `B` `0.667 / 0.400`, `NK` `0.588 / 0.714`, `T` `0.843 / 0.431`.

### Hypothesis & Mechanism
1. Pure regression MSE spends ~95% of its gradient on fitting negative background noise inside single-antibody slides and never directly optimizes rare-positive ranking (`B ~1-4%`, `Baso/pDC ~1-2%`, `NK ~3%`) or cross-lineage separation (`Baso vs Mono/Neutro`, `NK vs T`, `B vs Neutro`).
2. Add a shared-latent linear 6-lineage classification head `model['lin'] = nn.Linear(NF, 6)` supervised by:
   - **Data-driven source-draw lineage gates (`bsccm/lineage.py`):** 2-component GMM valley between means (+ `median + 3*1.4826*MAD` guard on sparse markers, same functional form as `n097_separation.py`, fit STRICTLY on BSCCM source-draw rows `tr` with zero test-draw data!).
   - **Class-balanced masked binary focal loss (`--lineage-w 0.5`, `gamma = 1.5`, `pos_weight` clipped `[1, 20]`):** up-weights rare positives (`B`, `Baso/pDC`, `NK`) without fitting background-level amplitude regressions.
   - **Within-slide pairwise AUROC surrogate (`--lineage-auc-w 0.5` on `lin` + `0.25` on `reg[:, LIN_REG_COLS]`):** `softplus(-(s_pos - s_neg))` summed strictly over `(pos, neg)` pairs within each single-antibody slide in the batch, directly maximizing own-slide AUROC with 0% slide-offset leakage.
   - **Arm B (`--ext-lin-w 0.5` with `S-BIAD452`, `245,933` jointly-measured clean 5-lineage cells):** adds true 5-way mutually-exclusive joint lineage cross-entropy (`T, B, NK, Mono, Neutro`) on `model['lin'](h_ifc)[:, :5]` (zero test-draw BSCCM data; no hand-coded BSCCM priors).

### Arms (3 seeds `s0, s1, s2` x 2 directions = 12 runs, `--w-cls 0` on b01, `N137-A` reg base)
- **Paired baselines:** `n137a_reg` (3 seeds `s0, s1, s2`) and `ctrl_b400_3s`, plus `Plain-5` and `E14-wcls0`.
- **Arm A (`n140a_lin_s{0,1,2}_{b10,b01}`):** `N137-A` base (`--timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995`) + `--lineage-w 0.5 --lineage-auc-w 0.5`.
- **Arm B (`n140b_lin_ext_s{0,1,2}_{b10,b01}`):** Arm A + `--ext-ifc external/sbiad452_pack --ext-test-donor none --ext-w 0.25 --ext-lin-w 0.5`.

### Pre-registered Verdict Rules
- **PRIMARY (best of Arm A / Arm B 3-seed ensemble vs `n137a_ens3` AND 3-seed mean vs `n137a_reg_3s`):**
  - 6-lineage `bal_acc6` beats `n137a_ens3` (`0.6523`) by `>= +0.025` (reaching `>= 0.677`) AND 3-seed mean `bal_acc6` beats `n137a_reg_3s` AND pairwise `pair_mean > 0.9119` (`own_mean > 0.9114`), with `slide_ctrl <= 0.055`, AND `mean8 >= n137a_reg - 0.005` and `min8 > 0.411` on `n140` ensemble or `Plain-5 + n140`.
- **Secondary:** Per-lineage recall (`Baso/pDC`, `B`, `NK`, `T`, `Mono`, `Neutro`), 15-pair AUROCs (`T vs B`, `B vs Neutro`, `Neutro vs Baso/pDC`, `T vs NK`), `lin` head vs `reg` head comparison, draw-0 `cls3` accuracy (`b10`), `GOAL.md` `min8/mean8/wf_mean8`, `Plain-5 + N140`, `E14-wcls0 + N140`.
- **Kill:** BOTH Arm A and Arm B fail to improve `bal_acc6` or `pair_mean` over `n137a_ens3`, OR degrade `mean8` by `> 0.015`.
- **Compute:** 12 runs on 3 `dc-hwai` nodes (~35-45 min, ~6-8 GPU-h).
- **Novelty:** First joint masked focal + within-slide pairwise AUROC + 246k-cell multi-lineage joint CE head on BSCCM shared label-free latent.

## Changes
- Implemented `bsccm/lineage.py` (strictly source-draw GMM-valley + MAD-guard gates, 245,933-cell mutually exclusive `S-BIAD452` 5-lineage labels, `masked_focal_bce`, `within_slide_pairwise_auc_loss`, `ext_lineage_ce`) and wired `--lineage-w`, `--lineage-auc-w`, `--ext-lin-w` into `scripts/train_lf.py`; 20/20 tests pass in `tests/test_BSCCM_lineage_cc.py` (commit `82fb7b4`).
- Ran 12 runs (`Arm A` BSCCM-only `n140a_lin` x 3 seeds x 2 dirs + `Arm B` `+S-BIAD452 5-lineage CE` `n140b_lin_ext` x 3 seeds x 2 dirs) on 3 `dc-hwai` nodes (`15996459` 29m54s, `15996460` 48m10s, `15996461` 49m31s; all exit 0:0).

## Evidence
- Scored via `.agent-research/results/N140-direct-6-lineage-classification-optimiza/BSCCM_score_n140_cc.py` (`BSCCM_n140_{scores,confusion,pairs,seeds,plot}.csv`, plot `.agent-research/plots/bal-acc-6_2026-12-11_1816.png`, pfig figure `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N140_lineage_classification/`):
  - **15-pair lineage AUROC record:** `N140-A [lin]` reaches 3-seed mean `pair_mean = 0.9196 +- 0.0056` (`ens3 = 0.9212`, `s2 = 0.9251`) vs `n137a_reg 0.9090 +- 0.0009` (`+0.0106`), `ctrl_b400_3s 0.9054` (`+0.0142`), and `E14-wcls0 0.9119` (`+0.0093` on ens3), with the lowest slide-control leakage of any model (`0.0370` vs `0.0434`).
  - **Hardest-pair breakthroughs (ens3 `n140a_ens3 [lin]` vs `n137a_ens3` / `E14-wcls0`):** `Neutro vs Baso/pDC` **`0.9033`** (`+0.0702` vs `0.8331`), `NK vs Baso/pDC` **`0.9708`** (`+0.0424`), `B vs Neutro` **`0.8748`** (`+0.0357`), `Mono vs Neutro` **`0.9658`** (`+0.0216`), `T vs NK` **`0.8652`** (`+0.0252`), `own_mean` `0.9147` (`reg+lin 0.9150`).
  - **6-class balanced accuracy & rare-lineage recall:** `n140a_ens3 [reg+lin]` reaches `bal_acc6 = 0.6623` (vs `n137a_ens3 0.6523`, `E14-wcls0 0.6462`); `Baso/pDC (CD123)` recall jumps from `0.3837` -> **`0.5151`** (`A[lin]`) and **`0.5251`** (`B[lin]`, `+0.158` over `n137a` 3s mean!), and `NK (CD56)` recall jumps from `0.6513` -> **`0.7342`** (`A[lin]`) and **`0.7637`** (`B[lin]`, `+0.112`).
  - **Trade-offs & GOAL.md metrics:** Adding `--lineage-auc-w` directly onto continuous `reg` hurt `CD19`/`T vs B` (sparse 1-4% B cells in minibatches: `own_B 0.842 -> 0.785`, `CD19 0.407 -> 0.372`, 3-seed `min8 0.3721`, `mean8 0.6550`), while `Plain-5 + n140a` reached `GOAL 0.7075, mean8 0.6800, min8 0.4212`. Does not meet the `+0.025 bal_acc6` PRIMARY bar (`+0.0100` achieved) or single-model `min8 > 0.411` (`0.3721`) -> **FLAT** on strict PRIMARY (`value = 0.3721`).

## Outcome
**FLAT** on `GOAL.md` `min8` (`0.3721` vs `0.411` bar; `.agent-research/plots/bal-acc-6_2026-12-11_1816.png`) and strict `+0.025 bal_acc6` bar (`0.6623` vs `0.6523`, `+0.0100`), with a clear **6-lineage separability & rare-lineage record**: `N140-A [lin]` sets a new 15-pair AUROC high (`0.9212 ens3, 0.9251 s2`, lowest slide leakage `0.0370`, `Neutro vs Baso/pDC +0.070`, `Baso/pDC recall +0.158`, `NK recall +0.112`). Lesson: keep ranking/focal losses on the `lin` classification head only (`0.0 * reg`), never backprop rare-slide focal ranking into continuous `CD19` `reg`.

## Outputs
- `bsccm/lineage.py`, `scripts/train_lf.py`, `tests/test_BSCCM_lineage_cc.py`
- `.agent-research/results/N140-direct-6-lineage-classification-optimiza/BSCCM_{n140_node1_cc.cmds,n140_node2_cc.cmds,n140_node3_cc.cmds,score_n140_cc.py,make_figures_n140_cc.py,n140_scores.csv,n140_confusion.csv,n140_pairs.csv,n140_seeds.csv,n140_plot.csv}`
- `.agent-research/plots/bal-acc-6_2026-12-11_1816.png`
- Home figures: `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N140_lineage_classification/`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n140a_lin_s{0,1,2}_{b10,b01}`, `/p/scratch/hai_1421/bsccm/runs/n140b_lin_ext_s{0,1,2}_{b10,b01}`

## Next
Hit STALL 5/5 -> run autonomous `work-review` before opening any new `exp` item, while completing already-open `N129` (`15996329` ex0 SSL).
