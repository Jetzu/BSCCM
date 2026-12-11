# N142 · Uncensored inductive multi-label vs 7-class complementary lineage classification with decoupled reg on N137-A

type: exp · date: 2026-12-11 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Optimize 6-lineage WBC classification (`T, B, NK, Mono, Neutro, Baso/pDC`) WITHOUT hurting continuous `min8 >= 0.80` marker alignment (`CD19` / `CD123` / `HLA-DR`), directly addressing the root causes proved in `N141` review & red-team reproduction: (1) `b01 CD3` left-censoring pulling GMM valley to `-0.143`, (2) broken 1-of-6 exclusivity (`b01` gate sum `1.0378`, `NKT/NK/pDC` overlap, `~8.9%` unlabeled Eos/double-negatives), (3) `N140`'s `0.5*auc` gradient into `reg` hurting `CD19` (`min8 0.3721`), and (4) transductive `Z`-scoring & extreme `pos_weight=20` overfitting sparse tails in `b01`.

## Plan
- **Novelty vs N140:** (a) Floor-clamped spike filtering in `gmm_valley_threshold` (`bsccm/lineage.py`); (b) strictly decoupled `reg` (`--lin-reg-auc-mult 0.0`); (c) moderated `--lin-pos-w-cap 6.0` + Menon ICLR 2021 source-prior logit adjustment (`--lin-la-tau 0.5`); (d) clean head-to-head comparison on `N137-A ConvNeXt-B400` (`--timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995`, `--w-cls 0.5` b10 / `0.0` b01, seeds `0,1,2` x 2 dirs = 12 runs, 3 `dc-hwai` nodes) of:
  - **Arm A (`n142a_mlabel`):** Decoupled multi-label logit-adjusted focal BCE (`--lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0`), respecting biological multi-positivity (`CD56+CD3+` NKT, `CD16+` NK, `CD123+` pDC/Baso/Mono) and all-zero `Eos`.
  - **Arm B (`n142b_compl7`):** 7-class `(+Other/Eos)` Chou et al. ICML 2020 Surrogate Complementary Softmax + Menon prior adjustment (`--lin-compl-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0`), routing non-partition negatives to `Other`.
- **Baselines:** `n137a_reg_3s` (`min8 0.4072`, fixed-gate Z `bal6_b01 0.6396`, `pair_mean 0.9090`), `n140a_lin_3s` (`min8 0.3721`, legacy `bal_acc6 0.6535`/`0.6623`, `pair_mean 0.9212`), `E14-wcls0` (`min8 0.3908`, `pair_mean 0.9119`).
- **Pre-registered PRIMARY Evaluation (`BSCCM_score_n142_cc.py`):**
  1. Uncensored inductive fixed-gate `bal_acc6` (raw Menon-calibrated logits AND Z-scored, reporting `b10` & `b01` separately) + **multi-label macro PR-AUC** & `own_mean` AUROC.
  2. `15-pair AUROC` (`pair_mean` overall, `b10`, `b01`, `T_vs_B`, `Neutro_vs_Baso`) with `slide_ctrl <= 0.042`.
  3. Continuous `min8 >= 0.407` (reg preservation vs `n137a_reg_3s`).
  - **Win criterion:** Beats `n137a_ens3` AND `n140a_ens3` on fixed-gate `bal_acc6` AND macro `PR-AUC`, improves `b01 pair_mean > 0.9152`, keeps `slide_ctrl <= 0.042`, AND preserves `reg` `min8 >= 0.407` (`> n140a 0.3721`).
  - **Kill criterion:** Neither Arm A nor Arm B beats `n137a_ens3` on fixed-gate inductive `bal_acc6` and `b01 pair_mean` -> retire 1-of-K lineage loss tuning on raw 128px features and pivot immediately to `N144` (`--dual-zoom 2` + nonlinear MoE/prototype decoder) + `N143` (`S-BIAD452` LODO + OOF `Plain-5` distil).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N142 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N142 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N142-slug/ + external absolute paths -->

## Next
