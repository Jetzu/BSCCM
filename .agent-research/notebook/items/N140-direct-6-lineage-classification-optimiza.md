# N140 · Direct 6-lineage classification optimization (masked focal + within-slide pairwise AUROC + S-BIAD452 5-lineage CE) on N137-A ConvNeXt-B400 (3 seeds)

type: exp · date: 2026-12-11 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N140 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N140 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N140-slug/ + external absolute paths -->

## Next
