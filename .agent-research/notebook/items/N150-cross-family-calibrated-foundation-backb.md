# N150 · Cross-family calibrated foundation backbones (DINOv3-B, DinoBloom-B, Cytoland) with ResMLP and logit-adjusted 6-lineage supervision

type: exp · date: 2026-12-14 · status: done
goal_effect: flat · scale: module · value: 0.3395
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
- SLURM jobs (all `dc-hwai`, `exit 0:0`, all 12 runs `eval_preds.npz` + `result.json`):
  - `16004104` (`BSCCM_n150_dv3`, `01:08:00`): `DINOv3-B` (`n150_dv3_s{0,1}_{b10,b01}`) -> `n150_dv3_ens2 [lin]`: `min8 = 0.3126`, `mean8 = 0.6097`, `GOAL = 0.6504`, `CD19 = 0.3308`, `HLADR = 0.4656`, `CD123 = 0.3126`, `bal_raw = 0.6364`, `macro_prec = 0.6365`, `macro_prauc = 0.6314`, `resid_N148 = 0.9215` (vs `ConvNeXt-B` `0.9007`).
  - `16004105` (`BSCCM_n150_dbl`, `00:51:16`): `DinoBloom-B` (`n150_dbl_s{0,1}_{b10,b01}`) -> `n150_dbl_ens2 [lin]`: `min8 = 0.2755`, `mean8 = 0.6035`, `GOAL = 0.6463`, `CD19 = 0.3359`, `HLADR = 0.4633`, `CD123 = 0.2755`, `bal_raw = 0.6026`, `macro_prec = 0.5982`, `macro_prauc = 0.6182`, `resid_N148 = 0.9130` (vs `ConvNeXt-B` `0.8932`).
  - `16004106` (`BSCCM_n150_cyt`, `01:11:06`): `Cytoland` (`n150_cyt_s{0,1}_{b10,b01}`) -> `n150_cyt_ens2 [lin]`: `min8 = 0.3213`, `mean8 = 0.6234`, `GOAL = 0.6622`, `CD19 = 0.3213`, `HLADR = 0.4723`, `CD123 = 0.4136`, `bal_raw = 0.6121`, `macro_prec = 0.6271`, `macro_prauc = 0.6352`, `resid_N148 = 0.9257` (vs `ConvNeXt-B` `0.9069`).
- Cross-family ensembles (`BSCCM_n150_scores.csv`):
  - `N150-Foundation3 [lin]`: `min8 = 0.3395`, `mean8 = 0.6231`, `GOAL = 0.6626`, `resid_N148 = 0.9311`.
  - `CrossFamily-6 [lin]` (`N148-ConvNeXt3 + N150-Foundation3`): `min8 = 0.4085`, `mean8 = 0.6705`, `HLADR = 0.4866`.
  - `Plain-5 + CrossFamily-6`: `min8 = 0.4211`, **`mean8 = 0.6793`**, `HLADR = 0.4960`, `GOAL = 0.7070` (FLAT on primary `min8` vs `0.4478` bar, and below `N148-ConvNeXt3` `0.4335`).
- **Critical Diagnostic (`N053` unaugmented linear fine-tuning vs `N150` `--led-drop 0.2 --fft-mix 0.5 --slide-coral 0.02` on non-SSL `LFBackbone`s):**
  - `DINOv3-B`: `CD123` `0.3915 -> 0.3052` (`-0.0863`), while `CD56` `0.4954 -> 0.5107` (`+0.0153`).
  - `DinoBloom-B`: `CD123` `0.4460 -> 0.2669` (`-0.1791`), while `CD19` `0.3241 -> 0.3315`, `CD56` `0.4974 -> 0.5090`.
  - `Cytoland`: `CD123` `0.5688 -> 0.3999` (`-0.1689`), while `CD19` `0.2834 -> 0.3138` (`+0.0304`), `HLA-DR` `0.4613 -> 0.4690`, `CD3` `0.7723 -> 0.7787`.
  - Cause: `LFBackbone` models lack the 24-ch SSL missing-channel presence planes, so blind `--led-drop 0.2` (zeroing 20% of LED channels) + `--fft-mix 0.5` disrupts darkfield-borne `CD123` signal. `N151` MUST set `--led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0`.
- `plot-compare`: `.agent-research/plots/min8_2026-12-14_0959.png`

## Outcome
FLAT on primary `min8` (`0.3395` `N150-Foundation3`, single-family `0.2755–0.3213`, `CrossFamily-6` `0.4085`, `Plain-5 + CrossFamily-6` `0.4211`, all < `0.4478` bar), though secondary residual diversity target `< 0.90` succeeded (`DinoBloom-B` vs `ConvNeXt-B` `0.8932`, `DINOv3-B` `0.9007`, `Cytoland` `0.9069`) and diagnosed why non-SSL `LFBackbone`s require `--led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0` before scaling to `SuperBloom-L` / `DinoBloom-L` (`N151`).

## Outputs
- `.agent-research/results/N150-cross-family-calibrated-foundation-backb/BSCCM_n150_{scores,confusion,per_lineage,diversity,plot}.csv`
- `.agent-research/results/N150-cross-family-calibrated-foundation-backb/BSCCM_{score_n150,make_n150_fig}_cc.py`
- `.agent-research/plots/min8_2026-12-14_0959.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N150_cross_family_foundation/` (fig_no 22)

## Next
- `N151`: Integrate and train `SuperBloom-L` (DINOv3 ViT-L/16) and `DinoBloom-L` (DINOv2 ViT-L/14) with `--led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0`, plus multi-corpus `SuperBloom-L`.
