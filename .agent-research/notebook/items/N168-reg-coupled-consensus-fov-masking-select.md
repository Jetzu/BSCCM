# N168 · Reg-coupled consensus FOV masking, selective CD19/CD56 fov-re, hard-neg reg ranking, and Cleanet HLA-DR prior (ConvNeXt-B)

type: exp · date: 2026-12-18 · status: done
goal_effect: flat · scale: paradigm · value: 0.4471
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
- Implemented `TrainAdapters(..., active_cols=...)` filtering and `--fov-re-targets` in `bsccm/heads.py` & `scripts/train_lf.py`, `readout.` zero weight-decay exemption (`or a.fov_re > 0`), and `ONLY_GLOB` regression spike masking (`compute_bsccm_lineage_gates(..., return_only_glob=True)` + `--reg-mask-only-glob 1` in `bsccm/lineage.py` & `scripts/train_lf.py`); unit-tested cleanly (`tests/test_n168_n170_modules.py`, 13 passed).
- Ran 4 Stage-2 `ConvNeXt-Base` (`B400` SSL, warm-started from `n159_s1_cnxb_s{0,1}_{b10,b01}`) runs (`n168_s2_cnxb_s{0,1}_{b10,b01}`, SLURM `16022674`, `00:17:54`, exit `0:0`, zero tracebacks) coupling `reg` to consensus FOV masking (`--reg-mask-only-glob 1`), `--lin-reg-auc-mult 0.5`, selective `--fov-re 0.5 --fov-re-targets single:CD19,single:CD56`, and active Cleanet `HLA-DR` prior (`--coexp-w 0.25 --coexp-warmup 0`).
- Scored standalone + ensembles via `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_score_n168_n170_cc.py`.

## Evidence
- **Standalone `n168_s2_cnxb_ens2 [lin]` vs `n159_s2_cnxb_ens2 [lin]` (`BSCCM_n168_n170_scores.csv`, `BSCCM_n168_n170_bootstrap.csv`):**
  - Seeds: `s0 min8 = 0.4421` (vs `n159 s0 0.4394`), `s1 min8 = 0.4362` (vs `n159 s1 0.4298`); 2-seed ensemble reaches **new single-model `min8 = 0.4471`** (vs `N159 0.4426`), `mean8 = 0.6752` (`+0.0024 [-0.0002, +0.0050] p=0.9630`), `GOAL = 0.7022`.
  - Targeted markers: `HLA-DR = 0.4968` (`+0.0133` vs `N159 0.4835`), `CD19 = 0.4471` (`0.6410` within-FOV), `CD56 = 0.5339` (`+0.0015 p=0.9325`; `0.6241` within-FOV), `CD123 = 0.6065` (`>= 0.58`), `slide_ctrl = 0.0337` (`<= 0.038`).
  - Lineage classification: `bal = 0.6696`, `bal3 = 0.7370` (`+0.0068 p=0.8300` vs `N159 0.7301`), `macro_f1 = 0.6637`, `clean_bal = 0.7082`, `clean_bal3 = 0.7312`, `clean_rec_B = 65.4%`, `clean_rec_NK = 73.6%`.
- **4-seed ConvNeXt pool `N159+N165+N168+N169`:** sets **`min8 = 0.4474`**, `mean8 = 0.6759`, `clean_macro_prauc = 0.7707`, `slide_ctrl = 0.0316`.
- Plot: `.agent-research/plots/min8_2026-12-18_2018.png`.

## Outcome
**KEEP (passes 3 pre-registered Keep thresholds: `min8 = 0.4471 > 0.445`, `HLA-DR = 0.4968 > 0.495`, `bal3 = 0.7370 > 0.735`, while `CD123 = 0.6065 >= 0.58` and `slide_ctrl = 0.0337 <= 0.038`; FLAT vs GOAL `0.4478` noise bar `+0.0045 < 0.0350`):** Coupling continuous `reg` to `ONLY_GLOB` FOV-spike masking, selective zero-decay `CD19`/`CD56` random effects, and active Cleanet `HLA-DR` prior consistently improves both seeds and every targeted metric over `N159`.

## Outputs
- `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_n168_s2_cnxb_cc.cmds`
- `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_score_n168_n170_cc.py`
- `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_n168_n170_{scores,confusion,per_lineage,within_fov,bootstrap,external}.csv`
- `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_n168_plot.csv`
- `.agent-research/results/N168-reg-coupled-consensus-fov-masking-select/BSCCM_make_n168_n170_breakthrough_fig_cc.py`
- `.agent-research/plots/min8_2026-12-18_2018.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_cls_token_and_fov_coupled_breakthrough/`
- `/p/scratch/hai_1421/bsccm/runs/n168_s2_cnxb_s{0,1}_{b10,b01}`

## Next
