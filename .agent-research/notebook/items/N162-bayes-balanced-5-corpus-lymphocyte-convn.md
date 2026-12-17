# N162 · Bayes-balanced 5-corpus lymphocyte ConvNeXt-Large

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: paradigm · value: 0.4199
project: BSCCM

## Goal
Eliminate `N159`'s minority-prior double-shift (`--lin-pos-w-cap 35.0` stacked with `--lin-la-tau 1.0`, which pushed `b01 L_NK` mean to `+1.78` and depressed `T` recall to `56.8%`), scale our winning lymphocyte-cleaned multi-corpus recipe to the **198M `ConvNeXt-Large`** (`200`-ep SSL) backbone, and add **11-donor `BBBC045` (`T, B, Mono, Neutro`)** alongside `LymphoMNIST` (`T, B`), `S-BIAD452` (`5`-lin + 9 markers), and Healthy `Cleanet A8` (`5`-lin + 7 markers) in a **5-corpus Stage-1 -> Stage-2** training pipeline.

## Plan
- **Hypothesis:** Setting `--lin-pos-w-cap 2.0 --lin-la-tau 1.0` removes the double-counted prior bias from `multilabel_logit_adjusted_focal` so precision/recall across `T`, `B`, `NK` rebalances without sacrificing rare-class recall; adding 11-donor `BBBC045` (`CRF186,CRF59` held out) anchors `T`/`B`/`Mono`/`Neutro` against ImageStream donor diversity, while `ConvNeXt-Large` (twice the channel width and capacity of `ConvNeXt-Base`) boosts `T vs NK` / `B vs NK` discrimination and 8-marker continuous alignment (`CD123`, `HLA-DR`, `CD19`).
- **Baselines (`N159` Stage-2 ConvNeXt-B & `N148-ConvNeXt-L`):**
  - `n148_cnxl_ens3 [lin]`: `min8 = 0.4359`, `mean8 = 0.6736`, `bal_raw = 0.6632`.
  - `n159_s2_cnxb_ens2 [lin]`: `min8 = 0.4426`, `mean8 = 0.6728`, `bal_raw = 0.6680`, `macro_f1 = 0.6618`, `macro_prauc = 0.6969`, `bal3 = 0.7301` (`CLEAN bal6 = 0.7057`, `CLEAN T/B/NK = 70.7 / 63.5 / 73.1%`).
  - Current best ensemble (`N159+SBL2 [lin]`): `min8 = 0.4392`, `mean8 = 0.6804`, `bal_raw = 0.6865`, `CLEAN bal6 = 0.7252`, `bal3 = 0.7474`, `macro_prauc = 0.7002`.
- **Runs (`BSCCM_n162_s1_cnxl_cc.cmds` & `BSCCM_n162_s2_cnxl_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n162_s1_cnxl_s{0,1}_{b10,b01}`): `convnext_large` (`n110_ssl_cnxl_200_ex{0,1}`), `8` ep, `--bs 256 --lr 4e-4 --lin-pos-w-cap 2.0 --lin-la-tau 1.0 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --ext-lin-packs lymphomnist,bbbc045 --ext-bbbc-val-donors CRF186,CRF59 --ext-lin-packs-w 0.35` + `S-BIAD452` + Healthy `Cleanet` (`HD PBMC, HD BM 1`; `HD BM 2` held out) + `--dataset-film 1 --save-ext-eval 1`.
  - Stage-2 (`n162_s2_cnxl_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish from Stage-1 `ckpt.pt` (`--lr 1e-4 --enc-lr-mult 0.25 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --lin-pos-w-cap 2.0 --lin-la-tau 1.0`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 beats `N159` on `bal_raw > 0.672` or `macro_f1 > 0.670` or `macro_prauc > 0.700` while maintaining `min8 >= 0.43`, OR pushes the 4-family ensemble above `N159+SBL2` (`bal_raw > 0.6865` / `CLEAN bal6 > 0.7252` / `bal3 > 0.7474`).
  - Kill if Stage-2 trails `N148 ConvNeXt-L` (`bal_raw < 0.6632` and `min8 < 0.435`).
- **Novelty vs prior work:** First Bayes-balanced 5-corpus (`BSCCM + S-BIAD452 + Cleanet A8 + LymphoMNIST + BBBC045`) Stage-1 -> Stage-2 pipeline on 198M `ConvNeXt-Large` eliminating the `pos_w + la_tau` double prior shift.

## Changes
- Ran 198M `ConvNeXt-Large` (`n110_ssl_cnxl_200`) across 5 corpora (`BSCCM + S-BIAD452 + Healthy Cleanet 5-lin + LymphoMNIST + BBBC045 CRF186,CRF59`) with `--lin-pos-w-cap 2.0 --lin-la-tau 1.0`, Stage-1 -> Stage-2 BSCCM polish.

## Evidence
- **SLURM runs:** Stage-1 `16013523` (`01:45:06`) -> Stage-2 `16016903` (`00:21:26`), `/p/scratch/hai_1421/bsccm/runs/n162_s{1,2}_cnxl_s{0,1}_{b10,b01}` (Stage-1 external held-out: `BBBC045 = 96.78%`, `LymphoMNIST = 91.54%`, `Cleanet r7 = 0.4237`, `S-BIAD452 r9 = 0.6693`).
- **Stage-2 per-seed & 2-seed ensemble vs `N148 ConvNeXt-L` (`BSCCM_n159_n164_scores.csv`, `BSCCM_n162_plot.csv`):**
  - `s0`: `min8 = 0.4202`, `bal = 0.6465`, `clean_bal = 0.6824`; `s1`: `min8 = 0.4072`, `bal = 0.6620`, `clean_bal = 0.6998`.
  - **2-seed `n162_s2_cnxl_ens2`:** `min8 = 0.4199` (`< N148-L 0.4257`), `mean8 = 0.6619`, `bal = 0.6579` (`< 0.6667`), `macro_prauc = 0.6846`, `bal3 = 0.6925` (`CLEAN bal = 0.6911`, `T/B/NK = 69.8 / 57.1 / 67.8%`).
  - However, combining `N162` with `N163 DinoBloom-L` + `N164` (`Bayes5c-3Arch`) yields `bal = 0.6775`, `CLEAN bal = 0.7183`, and **49.6% global / 67.3% clean `B` recall**.
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1210-2.png)

## Outcome
**KILL standalone / FLAT on GOAL (`min8 = 0.4199`):** Reducing `--lin-pos-w-cap` from `35.0` to `2.0` under-weighted rare `B`/`NK`/`CD123` gradients (`N148-ConvNeXtL` `bal = 0.6667` vs `0.6579`). Superseded by keeping `pos_w_cap=35.0` in `N165`/`N166`.

## Outputs
- [BSCCM_n162_plot.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N162-bayes-balanced-5-corpus-lymphocyte-convn/BSCCM_n162_plot.csv)
- `.agent-research/plots/min8_2026-12-17_1210-2.png`

## Next
