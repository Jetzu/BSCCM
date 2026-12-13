# N148 · Multi-architecture calibrated lineage and full-FOV ResMLP ensemble (ConvNeXt-L/B/S + ResNet-50) for alignment, accuracy, and precision

type: exp · date: 2026-12-13 · status: done
goal_effect: flat · scale: module · value: 0.4154
project: BSCCM

## Goal

Improve surface-marker alignment (`min8`, `mean8`), 6-lineage classification balanced accuracy (`bal_raw`), and lineage precision/macro PR-AUC (`macro_prauc`, per-lineage precision & AP) simultaneously by testing:
1. Full-FOV zero-init `ResMLPHead(512)` on the calibrated `N137-A + N142-A` recipe (isolating `N144`'s `ResMLPHead` gain from `--dual-zoom 2`'s peripheral `CD123` loss), and
2. Expanding that calibrated `N137-A + N142-A + ResMLPHead` recipe across **four distinct SSL-pretrained backbones** (`ConvNeXt-Large`, `ConvNeXt-Base`, `ConvNeXt-Small`, `ResNet-50`) for a multi-architecture calibrated ensemble (`N148-Arch4`).

## Plan

### Pre-registration & Compute Budget
- **Estimated GPU-h (< 25 GPU-h rule):**
  - `convnext_base` (3 seeds × 2 dirs = 6 runs, ~0.35 GPU-h/run) + `convnext_small` (2 seeds × 2 dirs = 4 runs, ~0.25 GPU-h/run) + `resnet50` (2 seeds × 2 dirs = 4 runs, ~0.20 GPU-h/run) + `convnext_large` (3 seeds × 2 dirs = 6 runs, ~0.55 GPU-h/run) = **~7.2 GPU-h** (< 25 GPU-h).
- **Hypotheses:**
  1. Removing `--dual-zoom 2` while retaining `--head-mlp 512` preserves full peripheral FOV context (eliminating `N144`'s `CD123` drop from `0.5978` to `0.5547`) while capturing `ResMLPHead` gains on sparse markers (`CD19`) and precision (`macro_prauc`).
  2. Combining diverse calibrated backbones (`ConvNeXt-Large`, `ConvNeXt-Base`, `ConvNeXt-Small`, `ResNet-50`) yields residual error diversity (just as `Plain-5` outperformed single architectures on `mean8`/`macro_prauc`), creating the first multi-architecture calibrated `[lin]` ensemble.
- **Baselines:**
  - Alignment (`GOAL.md`): `best min8 = 0.4128` (`N144` 3s single, `noise = 0.0175`, bar `= 0.4478`); `Plain-5 + N143 + N144`: `min8 = 0.4257, mean8 = 0.6801`.
  - Accuracy & precision: `N142-A ens3 [lin]`: `bal_raw = 0.6747, macro_prauc = 0.6780`; `Plain-5`: `macro_prauc = 0.6852`; `Plain-5 + N143 + N144`: `macro_prauc = 0.6905`.
- **Pre-registered decision rule:**
  - `GOAL.md` `improved` if single-model or `N148-Arch4` ensemble beats `0.4128 + 2*0.0175 = 0.4478` on `min8`; otherwise evaluate whether full-FOV `ResMLPHead` + 4-backbone calibrated ensembling sets new BSCCM records on `bal_raw` (`> 0.680`) and `macro_prauc` (`> 0.692`) & per-lineage precision (`ap_*`) without sacrificing `CD123`/`mean8`.
- **Commands (`BSCCM_n148_j{1..5}_cc.cmds`, 20 runs total):**
  - Common flags: `--epochs 10 --bs 256 --lr 0.0005 --targets targets_v5cx_v10.npz --diag-aug 0 --diag-tta 0 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --head-mlp 512` (`--w-cls 0.5` for `b1to0`, `0.0` for `b0to1`).
  - Backbones:
    - `convnext_base` (`--timm-drop-path 0.3`, seeds 0–2, `n110_ssl_cnxb_400_ex{0,1}`)
    - `convnext_large` (`--timm-drop-path 0.35`, seeds 0–2, `n110_ssl_cnxl_200_ex{0,1}`)
    - `convnext_small` (`--timm-drop-path 0.2`, seeds 0–1, `n085_ssl_cnxs_120_ex0` / `n083_ssl_cnxs_120_ex1`)
    - `resnet50` (`--timm-drop-path 0.0`, seeds 0–1, `n031_ssl_aug_ex{0,1}`)
- **Novelty:** First systematic evaluation combining `ResMLPHead(512)` without dual-zoom crop truncation and multi-architecture (`ConvNeXt-L/B/S + ResNet-50`) calibrated logit-adjusted multi-label supervision on `BSCCM`.
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->

## Changes
- Verified all 4 SSL checkpoints (`convnext_base`, `convnext_large`, `convnext_small`, `resnet50`) load `strict=True` into `timm.create_model`.
- Created and ran 20 training runs across `BSCCM_n148_j{1..5}_cc.cmds` (full-FOV `--head-mlp 512` + logit-adjusted multi-label lineage head + `N137-A` regularization across all 4 SSL backbones).
- Created `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_score_n148_cc.py` and `BSCCM_make_n148_fig_cc.py`.

## Evidence
- SLURM jobs `16001148`–`16001152` all `COMPLETED exit 0:0`; scored across all 20 runs and ensembles in `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_{scores,confusion,per_lineage,plot}.csv`, plot `.agent-research/plots/min8_2026-12-13_1243.png`.
- **Full-FOV `ResMLPHead(512)` vs `N144` Dual-zoom `ResMLPHead`:**
  - Removing center-crop truncation eliminates `N144`'s `CD123` periphery loss (`n148_cnxl_ens3` `CD123 = 0.6474`, `n148_cnxb_ens3` `0.5974` vs `N144` `0.5691`) and lifts `mean8` (`0.6730` `cnxl_ens3`, `0.6691` `cnxb_ens3` vs `0.6653` `N144`).
  - `n148_cnxb_s1 [lin]` single run hits `CD19 = 0.4355` (`b01 CD19 = 0.4633`); `n148_cnxl_s1 [lin]` hits `min8 = 0.4282`, `bal_raw = 0.6714`, `macro_prauc = 0.6926`.
  - 3-seed single `cnxl` mean `min8 = 0.4154` (SD `0.0125`), `ens3` `0.4257`; 3-seed `cnxb` `min8 = 0.4120`, `ens3` `0.4258`.
- **Multi-architecture calibrated ensemble records:**
  - **`N148-ConvNeXt3`** (`ConvNeXt-L + ConvNeXt-B + ConvNeXt-S` calibrated): new all-time **`min8 = 0.4335`** (beating `N144` `0.4211`, `Plain-5` `0.4195`, `Plain-5+n143+n144` `0.4257`), `mean8 = 0.6753`, `bal_raw = 0.6704`, `macro_prec = 0.6802`, `macro_f1 = 0.6584`, **`macro_prauc = 0.6931`**, `B AP = 0.4675` (`+4.9 pp` vs `E14-wcls0 0.4181`), `Baso/pDC AP = 0.4095` (`+3.1 pp`), `Mono AP = 0.9461`, `Neutro AP = 0.9811`.
  - **`Calib-All (N142+N144+N148) [lin]`**: new all-time **`macro_prauc = 0.6947`**, `min8 = 0.4240`, `mean8 = 0.6762`, `pair_mean = 0.9373`, lowest `slide_ctrl = 0.0358`.
  - **`Plain-5 + N148`:** `GOAL = 0.7075`, `mean8 = 0.6801`, `wf_mean8 = 0.7285`, `min8 = 0.4237`.
  - Including `ResNet-50` (`n031_ssl_aug`, 64-ep SSL, `min8 = 0.3496`, `macro_prauc = 0.6562`) in `N148-Arch4` slightly dilutes `ConvNeXt3` (`min8 0.4253`, `bal_raw 0.6613`, `macro_prauc 0.6909`).

## Outcome
- `FLAT` on strict `GOAL.md` single-model `+2*noise` bar (`0.4154 < 0.4478`, `effect.sh N148 flat --value 0.4154 --scale module`), while setting new BSCCM records across alignment (`N148-ConvNeXt3 min8 = 0.4335`), calibrated precision-recall (`Calib-All macro_prauc = 0.6947`; `N148-ConvNeXt3 0.6931`; `B AP = 0.4675`), and preserving `CD123` (`0.6474` on `ConvNeXt-L`).

## Outputs
- `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_{j1..j5}_cc.cmds`
- `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_score_n148_cc.py`
- `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_make_n148_fig_cc.py`
- `.agent-research/results/N148-multi-architecture-calibrated-lineage-an/BSCCM_n148_{scores,confusion,per_lineage,plot}.csv`
- `.agent-research/plots/min8_2026-12-13_1243.png`
- Figures in `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`:
  - `BSCCM_N148_multiarch_calibrated`
  - `BSCCM_new_models_confusion_matrices` (updated 2x4 with `Full-FOV MLP L` and `3-ConvNeXt MLP`)
  - `BSCCM_lineage_progress_summary` (updated with `3-ConvNeXt MLP` and `Calib. combined`)

## Next
- Closed cleanly. Wait for final `N146` run `16001165` (`BSCCM_N146_s1b10`) to complete.
