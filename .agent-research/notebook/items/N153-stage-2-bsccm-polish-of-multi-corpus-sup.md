# N153 · Stage-2 BSCCM polish of Multi-Corpus SuperBloom-L and inductive cross-family ensemble calibration

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
1. Complete the 2-stage curriculum (`N149` pattern) for `Multi-Corpus SuperBloom-L` (`N151`): warm-start from `n151_sbl_mc_s{0,1}_{b10,b01}/ckpt.pt` via `--init-trunk-from` and run a BSCCM-only Stage-2 polish with anti-diagonal LED symmetry + cross-slide regularization (`--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`) while keeping `--led-drop 0.0` (ViT-safe rule, `K075`).
2. Integrate the ConvNeXt calibrated/plain family with Hematology ViT-Large (`N151 SuperBloom-L`, `N151 DinoBloom-L`, `N153 Stage-2 MC-SBL`, `N154 HiRes-352 SBL`, and `N155 ConvNeXt-GAR-CoExp`) using **strictly inductive** source-draw-only scaling (`Y[tr]` mean/SD; zero test-draw cell stats, fixing `N152` Red-Team finding).

## Plan
- **Hypothesis:** Stage-1 multi-corpus `SuperBloom-L` (`n151_sbl_mc`) learned strong hematology representations (Cleanet A8 `0.4759` record) but trailed on BSCCM (`min8 0.3415`, `mean8 0.6258`) due to multi-corpus gradient competition and missing BSCCM cross-slide/symmetry regularization. Polishing on BSCCM-only (`5` epochs, `lr=1e-4`, `enc_lr_mult=0.25`, `drop_path=0.15`, `ema=0.998`, `--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`) will recover BSCCM `min8` / `mean8` / 6-lineage accuracy while preserving external-corpus diversity for cross-family ensembling.
- **Baselines:**
  - Stage-1 MC-SBL (`N151`): `min8 = 0.3415`, `mean8 = 0.6258`, `GOAL = 0.6594`, `bal_raw = 0.6199`
  - Standalone 224px `SuperBloom-L` (`N151`): `min8 = 0.4127`, `mean8 = 0.6560`, `GOAL = 0.6832`, `bal_raw = 0.6482`
  - Best ConvNeXt calibrated (`N148-ConvNeXt3`): `min8 = 0.4335`, `mean8 = 0.6753`, `bal_raw = 0.6704`, `macro_prauc = 0.6931`
  - Previous best cross-family ensembles (`N151`): `ConvNeXt3+SBL min8 = 0.4383` / `bal_raw = 0.6668`; `Plain-5+ViTL mean8 = 0.6827` / `GOAL = 0.7090`
- **Runs (`BSCCM_n153_sbl_s2_cc.cmds`, 2 seeds x 2 draws = 4 runs on 1 H100 node):**
  - Init `--init-trunk-from /p/scratch/hai_1421/bsccm/runs/n151_sbl_mc_s{s}_{d}/ckpt.pt`
  - `--arch superbloom_l --targets targets_v5cx_v10.npz --epochs 5 --bs 128 --lr 1e-4 --enc-lr-mult 0.25 --drop-path 0.15 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --ema 0.998 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --dataset-film 1 --dataset-film-l2 1e-4 --grad-ckpt 1 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
- **Pre-registered Primary & Kill Criterion:**
  - Primary bar (module): clear `N151` `ConvNeXt3+SBL` (`0.4383` + noise `0.0175` -> `0.4558` for `improved` on GOAL; otherwise `flat` on GOAL) OR demonstrate strictly inductive cross-family Super-Ensemble gains (with 2,000-FOV paired bootstrap CI > 0) across `min8`, `mean8`, `GOAL`, and 6-lineage `bal_raw`/`macro_prauc` while improving Stage-2 over Stage-1 `n151_sbl_mc`.
  - Kill if Stage-2 degrades relative to Stage-1 `n151_sbl_mc` (`min8 < 0.3415` or `mean8 < 0.6258`) or collapses `CD123` (`< 0.45`).
- **Novelty vs prior work:** First Stage-2 BSCCM polish of Multi-Corpus `SuperBloom-L` combined with Red-Team-verified strictly inductive source-only (`Y[tr]`) cross-family ensemble calibration.

## Changes

## Evidence

## Outcome

## Outputs

## Next
