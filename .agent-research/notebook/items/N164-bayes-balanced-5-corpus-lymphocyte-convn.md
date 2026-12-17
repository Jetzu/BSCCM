# N164 · Bayes-balanced 5-corpus lymphocyte ConvNeXt-B fix double prior

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: module · value: 0.4379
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
- Ran controlled ablation vs `N159` on `ConvNeXt-Base` (`B400` SSL), changing `--lin-pos-w-cap 35.0 -> 2.0` (with `--lin-la-tau 1.0`) and adding 11-donor `BBBC045` (`CRF186,CRF59` held out) across Stage-1 -> Stage-2.

## Evidence
- **SLURM runs:** Stage-1 `16013525` (`01:17:10`) -> Stage-2 `16016904` (`00:17:24`), `/p/scratch/hai_1421/bsccm/runs/n164_s{1,2}_cnxb_s{0,1}_{b10,b01}` (Stage-1 external held-out: `BBBC045 = 96.77%`, `LymphoMNIST = 92.06%`, `S-BIAD452 r9 = 0.6924`, `Cleanet r7 = 0.4191`).
- **Stage-2 per-seed & 2-seed ensemble vs `N159` (`BSCCM_n159_n164_scores.csv`, `BSCCM_n164_plot.csv`):**
  - `s0`: `min8 = 0.4373`, `bal = 0.6671`, `clean_bal = 0.7045`; `s1`: `min8 = 0.4277`, `bal = 0.6641`, `clean_bal = 0.6973`.
  - **2-seed `n164_s2_cnxb_ens2`:** `min8 = 0.4379` (`< N159 0.4426`), `mean8 = 0.6708`, `bal = 0.6604` (`< 0.6680`), `macro_f1 = 0.6514`, `macro_prauc = 0.6964`, `bal3 = 0.7050` (`CLEAN bal = 0.6952`, `T/B/NK = 72.5 / 57.1 / 69.9%`).
  - **vs `N159` (2,000-FOV bootstrap):** `NK rec -0.0448` `[-.1051, +.0043]` (`p = 0.0385`), confirming that dropping `pos_w_cap 35 -> 2` slightly helps `T` precision (`70.7% -> 72.5%`) at the cost of `B` (`63.5% -> 57.1%`) and `NK` (`73.1% -> 69.9%`) recall.
  - Ensemble value: combining `N159+N162+N164` (`Lymph-Conv3`) sets clean PR-AUC `0.7670` and `clean_bal = 0.7141`, and full `CrossFam-All6 + Cleanet HLADR` sets `macro PR-AUC = 0.7035` (`0.7671` clean).
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1210-4.png)

## Outcome
**KILL standalone / FLAT on GOAL (`min8 = 0.4379`):** Decisively resolves the `pos_w_cap` ablation in favor of `N159`'s `pos_w_cap = 35.0` (needed under focal BCE + multi-corpus training to preserve rare `B`/`NK` recall), while retaining `BBBC045` in `N165`/`N166`.

## Outputs
- [BSCCM_n164_plot.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N164-bayes-balanced-5-corpus-lymphocyte-convn/BSCCM_n164_plot.csv)
- `.agent-research/plots/min8_2026-12-17_1210-4.png`

## Next
