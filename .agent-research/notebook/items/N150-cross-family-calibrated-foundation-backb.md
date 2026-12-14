# N150 · Cross-family calibrated foundation backbones (DINOv3-B, DinoBloom-B, Cytoland) with ResMLP and logit-adjusted 6-lineage supervision

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Test whether applying our winning calibrated recipe (`ResMLPHead(512)` + logit-adjusted multi-label 6-lineage supervision + `N137` anti-overfit regularization + `w_cls = 0` on `b0to1`) across **three genuinely distinct foundation model families** cached locally (`DINOv3-B` 256px global ViT, `DinoBloom-B` 224px hematology blood ViT, and `Cytoland` VSCyto2D ConvNeXtV2) yields low residual correlation vs ConvNeXt models (`resid < 0.90`) and lifts BSCCM alignment (`min8`, `mean8`), 6-lineage balanced accuracy (`bal_raw`), and macro precision/PR-AUC (`macro_prec`, `macro_prauc`) when ensembled across families.

## Plan
- **Arms (12 runs across 3 `dc-hwai` nodes, ~6–8 GPU-h):**
  - `n150_dv3`: `dinov3_b` (2 seeds × `b1to0`/`b0to1`, `bs=128`, `lr=5e-4`, `enc_lr_mult=0.1`, `drop_path=0.2`).
  - `n150_dbl`: `dinobloom_b` (2 seeds × `b1to0`/`b0to1`, `bs=128`, `lr=5e-4`, `enc_lr_mult=0.1`, `drop_path=0.2`).
  - `n150_cyt`: `cytoland` (2 seeds × `b1to0`/`b0to1`, `bs=256`, `lr=5e-4`, `enc_lr_mult=0.1`, `drop_path=0.2`).
  - Shared calibrated settings: `--targets targets_v5cx_v10.npz --epochs 10 --diag-aug 0 --diag-tta 0 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --head-mlp 512`, `--w-cls 0.5` (`b1to0`) / `0.0` (`b0to1`).
- **Pre-registered criteria:**
  - **Primary (`GOAL.md`):** Beat single-model `min8` bar `0.4478` (`0.4128 + 2 * 0.0175`).
  - **Secondary (Cross-Family Ensemble):** Residual correlation vs `N148-ConvNeXt3` `< 0.90` AND Cross-Family Ensemble (`N150 + N148` or `N150 + Calib-All`) beats current records (`min8 > 0.4335`, `bal_raw > 0.6747`, or `macro_prauc > 0.6947`).
- **Novelty:** Prior `N053` runs used plain MSE, no `w_cls=0` on `b0to1`, no `ResMLPHead(512)`, no logit-adjusted 6-lineage calibration, and no anti-overfit regularization; this is the first calibrated cross-family ViT + Hematology-ViT + Virtual-Staining-ConvNeXtV2 + SSL-ConvNeXt study.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N150 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N150 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N150-slug/ + external absolute paths -->

## Next
