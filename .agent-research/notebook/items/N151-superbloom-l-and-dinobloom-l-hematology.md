# N151 · SuperBloom-L and DinoBloom-L hematology ViT-Large for calibrated LF-marker alignment

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Integrate and evaluate 304M hematology-pretrained ViT-Large backbones — **SuperBloom-L** (`dinov3` ViT-L/16) and **DinoBloom-L** (`dinov2` ViT-L/14) — both BSCCM-calibrated and multi-corpus marker-aligned (`BSCCM + S-BIAD452 + Cleanet A8` via native pretrained 3-ch `PatchEmbed`), using ViT-safe regularization (`--led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0 --drop-path 0.1` fixed from `N150` diagnostic) to maximize inductive label-free -> surface marker alignment (`min8`, `mean8`) and 6-lineage classification. Strictly NO virtual staining and NO fluorescence inputs.

## Plan
- **Hypothesis:** Replacing 86M ViT-B/general backbones and eliminating the `N150` `--led-drop 0.2 --fft-mix 0.5 --slide-coral 0.02` collapse bug with 304M hematology-pretrained **SuperBloom-L** and **DinoBloom-L** will recover high-performing ViT-Large alignment (`CD123` + `HLA-DR` + `CD56` + `CD19`), maintain `< 0.90` cross-family residual correlation vs SSL ConvNeXt (`N148`/`N149-S2`), and push both standalone and cross-family alignment + 6-lineage classification beyond current best (`0.4335` best-of-arms / `0.4128` `GOAL.md`).
- **Three Pre-Registered Arms (12 runs across 3 `dc-hwai` 4× H100 nodes in parallel):**
  - **Arm A — `SuperBloom-L` BSCCM-Calibrated** (`n151_sbl_s{0,1}_{b10,b01}`, `BSCCM_n151_sbl_cc.cmds`, 8 epochs, `--time=04:00:00`):
    `--arch superbloom_l --bs 128 --lr 5e-4 --enc-lr-mult 0.1 --drop-path 0.1 --w-cls <0.5 b1to0 | 0.0 b0to1> --targets targets_v5cx_v10.npz --diag-aug 0 --diag-tta 0 --led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0 --ema 0.995 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --head-mlp 512 --grad-ckpt 1 --workers 8`
  - **Arm B — `DinoBloom-L` BSCCM-Calibrated** (`n151_dbl_s{0,1}_{b10,b01}`, `BSCCM_n151_dbl_cc.cmds`, 8 epochs, `--time=04:00:00`):
    Identical flags with `--arch dinobloom_l`.
  - **Arm C — `SuperBloom-L` Multi-Corpus Marker Alignment** (`n151_sbl_mc_s{0,1}_{b10,b01}`, `BSCCM_n151_sblmc_cc.cmds`, 6 epochs, `--time=05:00:00`):
    Same ViT-safe BSCCM flags + `--grad-ckpt 1 --save-ext-eval 1 --dataset-film 1 --dataset-film-l2 1e-4 --ext-ifc /p/scratch/hai_1421/bsccm/external/sbiad452_pack --ext-train-donors sample0,sample1 --ext-test-donor sample2 --ext-w 0.25 --ext-lin-w 0.25 --ext-cleanet /p/scratch/hai_1421/bsccm/external/cleanet_pack --ext-cleanet-donors 'HD PBMC,HD BM 1,AML BM 1,AML BM 2,AML BM 3,AML BM 4' --ext-cleanet-test-donors 'HD BM 2' --ext-cleanet-w 0.25 --ext-anneal cosine --ext-anneal-min 0.2 --workers 6` (native pretrained 3-ch `PatchEmbed` stems for S-BIAD452 and Cleanet A8).
- **Primary Verdict Rule:** Best cross-family ensemble (`N148 + N149-S2 + N151-SuperBloom-L`) or standalone `N151` arm `min8` vs `GOAL.md` bar (`best + 2 * noise = 0.4478` = `0.4128 + 2 * 0.0175`).
- **Secondary Metrics:** Per-marker `r` across all 8 single markers (`CD19, HLA-DR, CD56, CD123, CD45, CD3, CD14, CD16`), `mean8`, `GOAL`, 6-lineage `bal_raw / macro_prec / macro_prauc`, residual `r` vs `N148` ConvNeXt, and held-out unseen-donor external alignment on `S-BIAD452` (`sample2`, 9 markers + 5-lin) and `Cleanet A8` (`HD BM 2`, 7 markers).
- **Novelty:** First integration and multi-corpus marker-alignment evaluation of 304M `SuperBloom-L` and `DinoBloom-L` hematology foundation ViTs with native pretrained 3-ch external `PatchEmbed` stems and ViT-safe calibration (zero virtual staining).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N151 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N151 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N151-slug/ + external absolute paths -->

## Next
