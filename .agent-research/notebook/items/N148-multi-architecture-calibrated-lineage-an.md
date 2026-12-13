# N148 · Multi-architecture calibrated lineage and full-FOV ResMLP ensemble (ConvNeXt-L/B/S + ResNet-50) for alignment, accuracy, and precision

type: exp · date: 2026-12-13 · status: open
goal_effect: pending · scale: ?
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N148 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N148 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N148-slug/ + external absolute paths -->

## Next
