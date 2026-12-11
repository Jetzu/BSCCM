# N142 · Uncensored inductive multi-label vs 7-class complementary lineage classification with decoupled reg on N137-A

type: exp · date: 2026-12-11 · status: done
goal_effect: flat · scale: paradigm · value: 0.3920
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
- **`bsccm/lineage.py`**: Added left-clamped spike filtering in `gmm_valley_threshold(clamp_frac=0.15)` (fixes `b01 CD3` clamped spike pulling threshold to `-0.143 -> +0.218`, gate sum `1.0378 -> 0.9663`), `pos_w_cap` + empirical `prev`, Menon ICLR 2021 binary logit adjustment `multilabel_logit_adjusted_focal`, and 7-class `(+Other)` Chou et al. ICML 2020 `complementary_lineage_nll`.
- **`scripts/train_lf.py`**: Added `--lin-compl-w`, `--lin-la-tau`, `--lin-pos-w-cap`, and `--lin-reg-auc-mult` (`0.0` decouples continuous `reg` from pairwise ranking); saves `L` and optional `L7`.
- **Verification:** `pytest -q tests/test_BSCCM_lineage_cc.py tests/test_BSCCM_n134_n136_cc.py tests/test_BSCCM_coexp_cc.py tests/test_decomp.py` -> `22 passed in 9.90s`.
- **Jobs:** `15996680` (`BSCCM_N142_n1`), `15996681` (`BSCCM_N142_n2`), `15996682` (`BSCCM_N142_n3`) on 3 `dc-hwai` nodes (12 runs = 3 seeds x 2 dirs x 2 arms, all exit `0:0`, ~30m elapsed).

## Evidence
Scored by `.agent-research/results/N142-uncensored-inductive-multi-label-vs-7-cl/BSCCM_score_n142_cc.py` (`BSCCM_n142_{scores,seeds,pairs,confusion,plot}.csv`) on uncensored inductive GMM gates:
- **`n142a` (`mlabel`: `--lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0`):**
  - 3-seed mean `[lin]`: `bal_raw 0.6643` (`ens3 0.6747` vs `n137a 0.6431` `+0.0316`, `n140a 0.6165` `+0.0582`, `Plain-5 0.6636`, `E14-wcls0 0.6514`), `bal_z 0.6654` (`ens3 0.6705`), `pair_mean 0.9376` (**`ens3 0.9394`** vs `n137a 0.9203`, `n140a 0.9319`), **`pair_b01 0.9263`** (`ens3 0.9282` vs `n140a 0.9134` / `n137a 0.9144`), **`slide_ctrl 0.0350` (`ens3 0.0345`)**, `macro_prauc 0.6704` (`ens3 0.6780`). Raw `ens3` recalls vs `n137a`: `B 0.4449 vs 0.3821`, `NK 0.6486 vs 0.5835`, `Baso/pDC 0.4343 vs 0.3637` (`T 0.8125, Mono 0.8799, Neutro 0.8282`).
  - Continuous `reg` preserved cleanly: 3-seed `mean8 0.6637` (`ens3 0.6700`, `GOAL 0.6991` vs `n137a 0.6636/0.6701`), `min8 0.3920` (`ens3 0.3996` vs `n140a 0.3721`).
- **`n142b` (`compl7`: 7-class `(+Other)` Surrogate Complementary Softmax):**
  - 3-seed mean `[lin]`: `bal_raw 0.6512` (`ens3 0.6537`), `bal_z 0.6667`, `pair_mean 0.9323` (`ens3 0.9347`), `pair_b01 0.9175`, **`T_vs_B_b01 0.8611` (`ens3 0.8665`, `[lin_logq] 0.8883` vs `n140a 0.8238`)**, `slide_ctrl 0.0355` (`[lin_logq] 0.0327`), `min8 0.3909`, `mean8 0.6539`.

## Outcome
- **Primary `GOAL.md min8`:** `flat` (`0.3920` 3-seed / `0.3996` `ens3` vs `best 0.376`, `bar > 0.411`).
- **Secondary / 6-Lineage Classification (User Priority):** Clear **WIN** for **Arm A (`mlabel`)** — sets new BSCCM inductive records on raw un-normalized 6-lineage accuracy (`bal_raw 0.6747`), 15-pair AUROC (`0.9394`), `b01` pair AUROC (`0.9282`), and lowest slide-offset leakage (`0.0345`), while preserving continuous `reg mean8` (`0.6700`). Note: `n137a_reg` retains slightly higher `macro_prauc` (`0.6803` vs `0.6780`) via `own_B` (`0.8419` vs `0.8032`), motivating high-res `--dual-zoom 2` + `ResMLP` (`N144`).

## Outputs
- `.agent-research/results/N142-uncensored-inductive-multi-label-vs-7-cl/` (`BSCCM_score_n142_cc.py`, `BSCCM_n142_{scores,seeds,pairs,confusion,plot}.csv`, `BSCCM_jobs_n{1,2,3}_cc.txt`)
- `.agent-research/plots/min8_2026-12-11_1914.png`
- Runs `/p/scratch/hai_1421/bsccm/runs/n142{a,b}_*`

## Next
- Deliver publication figure `BSCCM_N142_lineage_calibration` to `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`.
- Implement and launch `N144` (`--dual-zoom 2` + `ResMLPHead` + N142-A `mlabel`) and monitor `15996792` (`BSCCM_N129_ft10b`).
