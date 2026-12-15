# N164 · Bayes-balanced 5-corpus lymphocyte ConvNeXt-B fix double prior

type: exp · date: 2026-12-15 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Directly test the ablation + expansion on `N159`'s exact `ConvNeXt-Base` (`B400` SSL) architecture: (1) replacing `--lin-pos-w-cap 35.0` with **`--lin-pos-w-cap 2.0`** while keeping `--lin-la-tau 1.0` to remove the `N159` double-counted prior shift that over-predicted `NK` in `b01` (`84.9%` vs `T 56.8%`), and (2) adding 11-donor **`BBBC045`** (`T, B, Mono, Neutro`) alongside `LymphoMNIST`, `S-BIAD452`, and Healthy `Cleanet A8` in Stage-1 -> Stage-2.

## Plan
- **Hypothesis:** In `multilabel_logit_adjusted_focal`, combining `--lin-la-tau 1.0` (`+log(pi/(1-pi))` logit shift) with `--lin-pos-w-cap 35.0` double-shifted minority class boundaries, causing `b01` `L_NK` mean `+1.78` (`L_B +3.00`) and excess `T -> NK` false positives (`18.8–20.0%`). Restraining `pos_w_cap = 2.0` under `tau_la = 1.0` while adding 11-donor `BBBC045` will restore `T` recall (`~70–80%`), maintain high `B`/`NK` recall, and raise overall `bal_raw`, `macro_f1`, and `macro_prauc` on the identical `ConvNeXt-Base` backbone.
- **Baselines (`N159` Stage-2 ConvNeXt-B):**
  - `n159_s2_cnxb_ens2 [lin]`: `min8 = 0.4426`, `mean8 = 0.6728`, `GOAL = 0.7004`, `bal_raw = 0.6680`, `macro_prec = 0.6681`, `macro_f1 = 0.6618`, `macro_prauc = 0.6969`, `bal3 = 0.7301`, `T/B/NK = (69.1 / 47.1 / 72.4%)` global, `CLEAN bal6 = 0.7057` (`T/B/NK = 70.7 / 63.5 / 73.1%`).
- **Runs (`BSCCM_n164_s1_cnxb_cc.cmds` & `BSCCM_n164_s2_cnxb_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n164_s1_cnxb_s{0,1}_{b10,b01}`): `convnext_base` (`B400`), `8` ep, identical to `N159` Stage-1 except `--lin-pos-w-cap 2.0` and `--ext-lin-packs lymphomnist,bbbc045 --ext-bbbc-val-donors CRF186,CRF59 --ext-lin-packs-w 0.35`.
  - Stage-2 (`n164_s2_cnxb_s{0,1}_{b10,b01}`): `5` ep BSCCM polish from Stage-1 `ckpt.pt`, identical to `N159` Stage-2 except `--lin-pos-w-cap 2.0`.
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 improves over `N159` on `bal_raw` (`> 0.672`) or `macro_f1` (`> 0.670`) or `macro_prauc` (`> 0.700`) with balanced `T/B/NK` recall (`T >= 0.74` with `NK >= 0.66`), while keeping `min8 >= 0.435`.
  - Kill if `bal_raw < 0.662` and `macro_f1 < 0.658`.
- **Novelty vs prior work:** Controlled ablation removing the double prior adjustment (`pos_w_cap 35 -> 2` under `la_tau=1.0`) plus 11-donor `BBBC045` expansion on identical `N159` `ConvNeXt-B`.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N164 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N164 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N164-slug/ + external absolute paths -->

## Next
