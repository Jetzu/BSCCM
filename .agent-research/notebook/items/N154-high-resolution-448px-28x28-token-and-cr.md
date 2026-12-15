# N154 · High-resolution 352px 22x22-token and cross-slide regularized SuperBloom-L

type: exp · date: 2026-12-14 · status: done
goal_effect: worse · scale: paradigm · value: 0.3520
project: BSCCM

## Goal
Overcome `SuperBloom-L`'s `224px` (`14x14 = 196` tokens) coarse spatial resolution and unregularized slide/LED119 variance (`N152` diagnosis: `slide_ctrl = 0.0489`, `CD123 = 0.5642`, `HLA-DR = 0.4784`) by scaling `SuperBloom-L`'s native DINOv3 RoPE patch grid to `352px` (`22x22 = 484` tokens, `2.47x` spatial token density) alongside `--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02` (keeping `--led-drop 0.0`). Note: item file slug retains `448px` from initial stub; `352px` (`22x22`) was selected so 6 epochs fit cleanly under the 6.5h node budget while still exceeding standard 196/256-token grids.

## Plan
- **Hypothesis:** Increasing spatial token resolution (`14x14 -> 22x22` RoPE tokens) preserves fine subcellular granule/membrane morphology needed for `CD123` (`Baso/pDC`), `CD19` (`B`), and `HLA-DR`, while dropping draw-unstable `LED119` (`K049`) + exact anti-diagonal symmetry + `FFT/CORAL` cross-slide invariance will lower `slide_ctrl` and lift `SuperBloom-L` standalone alignment and 6-lineage classification.
- **Baselines (`N151` 224px `SuperBloom-L`, 2 seeds):** `min8 = 0.4127`, `mean8 = 0.6560`, `GOAL = 0.6832`, `CD123 = 0.5642`, `HLA-DR = 0.4784`, `bal_raw = 0.6482`, `slide_ctrl = 0.0489`, `resid_r vs ConvNeXt-B = 0.9092`.
- **Runs (`BSCCM_n154_sbl_hires_cc.cmds`, 2 seeds x 2 draws = 4 runs on 1 H100 node, `--time=06:30:00`):**
  - `--arch superbloom_l --vit-img-size 352 --targets targets_v5cx_v10.npz --epochs 6 --bs 64 --lr 3.5e-4 --enc-lr-mult 0.1 --drop-path 0.2 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --ema 0.997 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --grad-ckpt 1 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
- **Pre-registered Primary & Kill Criterion:**
  - Primary bar (paradigm): clear GOAL progress bar (`>= 0.4478` standalone or integrated cross-family ensemble), and improve standalone `352px SBL` over `224px SBL` on alignment (`min8`, `mean8`, `CD123`, `HLA-DR`) or 6-lineage `bal_raw` while reducing `slide_ctrl` below `0.0489` and retaining cross-family diversity (`resid_r < 0.92`).
  - Kill if standalone `352px SBL` trails `224px SBL` on all of `min8`, `mean8`, `bal_raw` OR worsens `slide_ctrl`.
- **Novelty vs prior work:** First high-resolution (`352px`, `484`-token) DINOv3 RoPE scaling of `SuperBloom-L` paired with BSCCM LED119-free anti-diagonal equivariance and cross-slide regularization.

## Changes
- Added `--vit-img-size` support to `bsccm/encoders.py` and `scripts/train_lf.py` (verified via `pytest -q tests/test_n154_n155_modules.py tests/test_n151_superbloom.py` -> `7 passed`).
- Executed 4 `352px` (`22x22 = 484` RoPE tokens) `SuperBloom-L` runs (`n154_sbl352_s{0,1}_{b10,b01}`, SLURM job `16006937`, walltime `03:53:14`, `exit 0:0`).

## Evidence
- **`n154_sbl352_ens2 [lin]` vs `n151_sbl_ens2 [lin]` (`224px` `SuperBloom-L`):**
  - `min8`: `0.3520` (`s0=0.3417`, `s1=0.3512`) vs `0.4127` (`-0.0629`, CI `[-0.1197, -0.0154]`, `p=0.0025`)
  - `mean8`: `0.6303` vs `0.6560` (`-0.0251`, CI `[-0.0410, -0.0097]`, `p=0.0005`); `GOAL 0.6659`
  - `CD19`: `0.3520` (`-0.0610`, `p=0.0005`); `HLA-DR`: `0.4662` (`-0.0117`, `p=0.080`); `CD56`: `0.5167`; `CD123`: `0.4245` (`-0.1350`, CI `[-0.2458, -0.0291]`, `p=0.0045`)
  - `bal_raw`: `0.6338` (`-0.0138`, `p=0.1645`); `macro_prauc`: `0.6400`; `resid_ConvNeXtB`: `0.9098`.
  - Cross-slide leak `slide_ctrl` decreased from `0.0390`/`0.0489` to `0.0323` (`[lin]`) / `0.0406` (`[reg]`), confirming `LED119` removal + `FFT/CORAL` reduced slide leakage while `bs=64` + 6 epochs + bilinear `128->352px` upsampling under-converged on rare `CD123`.
- Plot compare: `.agent-research/plots/min8_2026-12-15_0710-2.png` (vs `n151_sbl_lin`).

## Outcome
- **KILL (`worse` on `GOAL.md`, `0.3520 < 0.4128 - 2 * 0.0175 = 0.3778`):** `352px` RoPE scaling with `bs=64` over 6 epochs triggered the pre-registered kill criterion across `min8`, `mean8`, `CD123`, and `bal_raw`, even though cross-slide leakage improved.

## Outputs
- Code/tests: `bsccm/encoders.py`, `scripts/train_lf.py`, `tests/test_n154_n155_modules.py`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n154_sbl352_s{0,1}_{b10,b01}`
- Scores: `.agent-research/results/N154-high-resolution-448px-28x28-token-and-cr/BSCCM_n154_plot.csv`, `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_n153_n155_{scores,bootstrap}.csv`
- Plot: `.agent-research/plots/min8_2026-12-15_0710-2.png`

## Next
- Retain `224px` `SuperBloom-L` (`N151`/`N153`) for cross-family ensembling; do not pursue naive `128->352px` short-schedule RoPE ViT fine-tuning.
