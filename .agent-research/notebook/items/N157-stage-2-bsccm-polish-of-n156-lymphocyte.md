# N157 · Stage-2 BSCCM polish of N156 lymphocyte-focused multi-corpus ConvNeXt-B

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Complete the 2-stage curriculum (`N149` pattern) for `N156` (`ConvNeXt-B` jointly supervised on BSCCM + `LymphoMNIST` `64k` BF T vs B + `S-BIAD452` + `Cleanet A8`), which already set external records (`S-BIAD452 r_mean_9 = 0.7227`, `LymphoMNIST 95.28%`) and beat `N149-S1` on BSCCM Stage-1 (`min8 = 0.4245` vs `0.4012`, `bal_raw = 0.6600`). Warm-start from `n156_cnxb_lymph_s{0,1}_{b10,b01}/ckpt.pt` via `--init-trunk-from` (inheriting `bsccm` `dataset_adapter` slice + EMA encoder/heads) and polish for 5 BSCCM-only epochs with `--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`.

## Plan
- **Hypothesis:** `N156` Stage-1 learned superior lymphocyte (`CD19`/`B`/`NK`/`HLA-DR`) features across three external cohorts while losing ~`0.04` on BSCCM `CD123` (`0.5948` vs `N149-S2 0.6532`) due to multi-corpus gradient dilution and lack of BSCCM anti-diagonal equivariance (`diag-aug/tta`). A 5-epoch Stage-2 BSCCM polish will recover `CD123` (`>= 0.64`) and lift BSCCM `min8` / `mean8` / `bal_raw` / `NK` & `B` separation, strengthening the `CrossFam-Full` Super-Ensemble.
- **Baselines:**
  - `N156` Stage-1 (`n156_lymph_ens2 [lin]`): `min8 = 0.4245`, `mean8 = 0.6667`, `GOAL = 0.6963`, `CD123 = 0.5948`, `HLA-DR = 0.4833`, `bal_raw = 0.6600`
  - `N149` Stage-2 ConvNeXt-B (`n149_s2_cnxb_ens3`): `min8 = 0.4101`, `mean8 = 0.6694`, `GOAL = 0.6981`, `CD123 = 0.6532`, `bal_raw = 0.6526` (`[lin] 0.6461`)
  - `N148` ConvNeXt-B (`n148_cnxb_ens3 [lin]`): `min8 = 0.4258`, `mean8 = 0.6691`, `GOAL = 0.6985`, `bal_raw = 0.6627`
- **Runs (`BSCCM_n157_s2_lymph_cc.cmds`, 1 H100 node, 2 seeds x 2 draws = 4 runs, `--time=01:00:00`):**
  - `--init-trunk-from /p/scratch/hai_1421/bsccm/runs/n156_cnxb_lymph_s{s}_{d}/ckpt.pt`
  - `--arch convnext_base --init-ssl /p/scratch/hai_1421/bsccm/runs/n110_ssl_cnxb_400_ex{0,1}/encoder_final.pt --targets targets_v5cx_v10.npz --epochs 5 --bs 256 --lr 1e-4 --enc-lr-mult 0.25 --ema 0.998 --timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --dataset-film 1 --dataset-film-l2 1e-4 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
  - Out dirs: `/p/scratch/hai_1421/bsccm/runs/n157_s2_lymph_s{0,1}_{b10,b01}`.
- **Pre-registered Kill / Keep Criterion:**
  - Keep if Stage-2 polish beats `N156` Stage-1 (`min8 > 0.4245` or `CD123 > 0.635`, `mean8 > 0.670`) AND matches or beats `N148 ConvNeXt-B` (`min8 >= 0.4258`, `mean8 >= 0.6691`, `bal_raw >= 0.6627`) / lifts the strictly inductive Cross-Family Super-Ensemble above `N151` (`min8 > 0.4383`, `mean8 > 0.6827`, `GOAL > 0.7090`) and `N148` (`bal_raw > 0.6704`, `macro_prauc > 0.6931`).
  - Kill if Stage-2 degrades `N156` (`mean8 < 0.6667` or `bal_raw < 0.655`).
- **Novelty vs prior work:** Stage-2 BSCCM equivariant adaptation of a `LymphoMNIST`-enriched multi-corpus encoder with prefix-sliced `DatasetAdapter` inheritance.

## Changes

## Evidence

## Outcome

## Outputs

## Next
