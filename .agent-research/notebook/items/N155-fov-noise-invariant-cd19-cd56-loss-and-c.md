# N155 · FOV-noise-invariant CD19/CD56 loss and Cleanet HLA-DR prior training objective

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Test a unified training objective for the `N148` calibrated `ConvNeXt-B` (`B400` SSL) recipe that directly addresses the two highest-leverage failure modes diagnosed in `N152`: (1) field-of-view background label offsets on `CD19`/`CD56` (`K054`/`K053`) via **target-selective within-FOV GAR loss** (`--wf-gar 0.8 --wf-cos 0.0 --wf-gar-targets single:CD19,single:CD56`) so clean markers (`CD45`, `CD3`, `CD14`, `CD16`, `CD123`, `HLA-DR`) retain global MSE calibration without `N134`'s global-MSE collapse, and (2) model-limited `HLA-DR` (`0.498` vs `0.962` ceiling) via the frozen external **Cleanet A8 `HLA-DR`-only** within-lymphocyte co-expression prior (`K055`, `--coexp-prior BSCCM_coexp_hladr_only.json --coexp-w 0.25 --coexp-warmup 2`).

## Plan
- **Hypothesis:** Applying pure centered within-FOV GAR (`cos_w=0`) selectively to `single:CD19,single:CD56` removes FOV-level background noise interference on dim targets without breaking global calibration on bright/rare targets (`CD123`, `CD45`), while the `HLA-DR`-only Cleanet prior lifts `HLA-DR` without the `CD19` drag observed when coupling `CD19`/`CD56` (`N132`).
- **Baselines (`N148` `ConvNeXt-B`, 3 seeds; `N137-A`, 3 seeds):**
  - `N148 ConvNeXt-B`: exact base recipe for `N155` (`min8 ~0.415`, `CD19/HLA-DR/CD123`, `bal_raw`).
  - Current best single-family calibrated ensemble `N148-ConvNeXt3`: `min8 = 0.4335`, `mean8 = 0.6753`, `bal_raw = 0.6704`.
- **Runs (`BSCCM_n155_fovgar_coexp_cc.cmds`, 2 seeds x 2 draws = 4 runs on 1 H100 node, `--time=02:30:00`):**
  - `--arch convnext_base --init-ssl /p/scratch/hai_1421/bsccm/runs/n110_ssl_cnxb_400_ex{0,1}/encoder_final.pt --targets targets_v5cx_v10.npz --epochs 10 --bs 256 --fov-batch 8 --wf-gar 0.8 --wf-cos 0.0 --wf-gar-targets single:CD19,single:CD56 --coexp-prior /p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N155-fov-noise-invariant-cd19-cd56-loss-and-c/BSCCM_coexp_hladr_only.json --coexp-w 0.25 --coexp-warmup 2 --lr 5e-4 --timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --diag-aug 0 --diag-tta 0 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
- **Pre-registered Primary & Kill Criterion:**
  - Primary bar (paradigm): clear `0.4478` `min8` bar (or improve `HLA-DR`/`CD19`/`CD56` over matched `N148 ConvNeXt-B` without dropping `CD123`/`CD45` and improve the cross-family ensemble).
  - Kill if `CD123` or `CD45` drops by `> 0.02` vs `N148 ConvNeXt-B` OR both `HLA-DR` and `CD19` fail to beat `N148 ConvNeXt-B`.
- **Novelty vs prior work:** Target-partitioned within-FOV GAR loss (noisy dim targets only, preserving clean targets on global MSE) jointly trained with an `HLA-DR`-only external Cleanet A8 co-expression prior and calibrated 6-lineage supervision.

## Changes

## Evidence

## Outcome

## Outputs

## Next
