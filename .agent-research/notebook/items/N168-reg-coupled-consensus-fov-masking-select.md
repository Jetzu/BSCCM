# N168 · Reg-coupled consensus FOV masking, selective CD19/CD56 fov-re, hard-neg reg ranking, and Cleanet HLA-DR prior (ConvNeXt-B)

type: exp · date: 2026-12-18 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Coupling `model['reg']` to every `N159` FOV/lymphocyte fix that previously only touched `model['lin']` (`--lin-reg-auc-mult 0.5` + `--reg-mask-only-glob 1` removing the `128+17` `CD19` FOV spikes from regression MSE + selective `--fov-re 0.5 --fov-re-targets single:CD19,single:CD56` with `wd=0.0` + `Cleanet HLA-DR` `--coexp-w 0.25 --coexp-warmup 0`) on `ConvNeXt-Base` Stage-2 equivariant polish (`n159_s1` warm-start).

## Plan
- **Hypothesis (`N167` Red-Team Diagnosis):** `N159`–`N166` set `--lin-reg-auc-mult 0.0`, left `128+17` `CD19` `ONLY_GLOB` neutrophil FOV spikes in `Mk`, and set `--fov-re 0` despite `44.2%/31.3%` FOV variance on `CD19` (`r_within_fov = 0.6383` vs `0.4426`). Coupling `reg` to `lin`'s consensus mask + hard-negative ranking, adding selective `wd=0.0` `fov-re` on `CD19`/`CD56` only (protecting `CD14`/`CD16`/`CD123`), and activating the external Cleanet `HLA-DR` prior for all 5 Stage-2 epochs will lift `CD19`/`CD56`/`HLA-DR` and `min8` without harming `T/B/NK`.
- **Baselines (`N159` Stage-2 `n159_s2_cnxb_ens2 [lin]`):** `min8 = 0.4426`, `mean8 = 0.6728`, `HLA-DR = 0.4835`, `CD56 = 0.5323`, `CD123 = 0.6076`, `bal = 0.6680`, `clean_bal = 0.7057`, `bal3 = 0.7301`.
- **Runs (`BSCCM_n168_s2_cnxb_cc.cmds`, 2 seeds x 2 draws = 4 GPUs on 1 H100 node, ~2 GPU-h):**
  `n168_s2_cnxb_s{0,1}_{b10,b01}` warm-started from `n159_s1_cnxb_s{0,1}_{b10,b01}/ckpt.pt`, 5 ep Stage-2 BSCCM polish with `--reg-mask-only-glob 1 --fov-re 0.5 --fov-re-targets single:CD19,single:CD56 --lin-reg-auc-mult 0.5 --coexp-prior BSCCM_coexp_hladr_only.json --coexp-w 0.25 --coexp-warmup 0`.
- **Pre-registered Keep / Kill Criterion:**
  - Keep if `n168_s2_cnxb_ens2` beats `N159` on `min8` (`> 0.445`) OR `HLA-DR` (`> 0.495`) OR `clean_bal` (`> 0.712`) / `bal3` (`> 0.735`) while keeping `CD123 >= 0.58` and `slide_ctrl <= 0.038`.
  - Kill if `min8`, `HLA-DR`, and `clean_bal` all fail to exceed `N159`, or `CD123 < 0.58`.
- **Novelty vs prior work:** First `reg`-coupled consensus-mask + selective zero-decay `--fov-re` + active Cleanet `HLA-DR` Stage-2 polish targeting `N167`'s diagnosed `reg`-decoupling bottleneck.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N168 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N168 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N168-slug/ + external absolute paths -->

## Next
