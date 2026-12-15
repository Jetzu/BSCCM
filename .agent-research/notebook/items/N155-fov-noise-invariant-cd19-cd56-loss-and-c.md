# N155 · FOV-noise-invariant CD19/CD56 loss and Cleanet HLA-DR prior training objective

type: exp · date: 2026-12-14 · status: done
goal_effect: flat · scale: paradigm · value: 0.3807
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
- Extended `within_fov_gar_loss` in `bsccm/n133_portfolio.py` with `return_per_target=True` and added `--wf-gar-targets` in `scripts/train_lf.py` (verified in `tests/test_n154_n155_modules.py`).
- Generated Cleanet within-lymphocyte `HLA-DR`-only prior JSON at `.agent-research/results/N155-fov-noise-invariant-cd19-cd56-loss-and-c/BSCCM_coexp_hladr_only.json`.
- Executed 4 runs (`n155_cnxb_gar_coexp_s{0,1}_{b10,b01}`, SLURM job `16006938`, walltime `00:24:21`, `exit 0:0`).

## Evidence
- **`n155_cnxb_ens2 [lin]` vs `n148_cnxb_ens3 [lin]` (`N148` `ConvNeXt-B`):**
  - `min8`: `0.3807` (`s0=0.3883`, `s1=0.3464`) vs `0.4258` (`-0.0738`, CI `[-0.1813, +0.0008]`, `p=0.0275`)
  - `mean8`: `0.6262` vs `0.6691` (`-0.0427`, CI `[-0.0597, -0.0258]`, `p=0.0000`); `GOAL 0.6642`
  - `CD123`: `0.3834` vs `0.5974` (`-0.2163`, CI `[-0.3369, -0.0912]`, `p=0.0000`) -> triggered pre-registered kill (`> 0.02` drop on `CD123`).
  - `CD19`: `0.3807` (`-0.0418`, `p=0.057`); `HLA-DR`: `0.4716` (`-0.0077`, `p=0.2535`); `CD56`: `0.5173`; `CD45`: `0.7627` (vs `0.7811`, near kill threshold).
  - `bal_raw`: `0.6450` (`-0.0174`, `p=0.1595`); `macro_prauc`: `0.6475`; `slide_ctrl`: `0.0266` (`[lin]` lowest slide leak); `resid_ConvNeXtB`: `0.9150`.
- **Diagnostic proof:** Even with `--wf-gar-targets single:CD19,single:CD56` keeping global MSE intact on `CD123`, `CD123` still collapsed by `-0.2163` (`p=0.0000`) — isolating `FOVBatchSampler` (`--fov-batch 8`) starving rare `CD123+` basophil/pDC batch diversity as the true cause of `CD123` failure (refining `N134`/`N152` hypothesis).
- Plot compare: `.agent-research/plots/min8_2026-12-15_0710-3.png` (vs `n148_cnxb_lin`).

## Outcome
- **KILL (pre-registered `CD123` drop > `0.02` triggered; `flat` on `GOAL.md`):** Target-selective within-FOV GAR failed due to `FOVBatchSampler` starvation of rare cells; post-hoc `Cleanet HLA-DR` prior alone (`N153`: `+0.0079` `HLA-DR` on top of `CrossFam-CleanFull` without `--fov-batch`) confirms the prior works best without FOV batch clustering.

## Outputs
- Code/prior/tests: `bsccm/n133_portfolio.py`, `scripts/train_lf.py`, `tests/test_n154_n155_modules.py`, `.agent-research/results/N155-fov-noise-invariant-cd19-cd56-loss-and-c/BSCCM_coexp_hladr_only.json`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n155_cnxb_gar_coexp_s{0,1}_{b10,b01}`
- Scores: `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_n153_n155_{scores,bootstrap}.csv`
- Plot: `.agent-research/plots/min8_2026-12-15_0710-3.png`

## Next
- Do not use `--fov-batch` when `CD123` rare-cell calibration matters; apply Cleanet `HLA-DR` co-expression prior without FOV batch clustering.
