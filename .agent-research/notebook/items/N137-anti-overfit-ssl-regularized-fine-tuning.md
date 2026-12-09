# N137 · Anti-overfit SSL-regularized fine-tuning (ConvNeXt drop-path + SSL-presence LED dropout + flat-field FFT/CORAL) and pure within-FOV centered MSE (3 seeds)

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Stop single-draw late-epoch overfitting of 89M-parameter ConvNeXt-B400 (observed in 6/6 control seeds between epochs 6-7 and 10, losing `-0.040..-0.046` on `HLA-DR`, `-0.020..-0.044` on `CD56`, and `-0.018..-0.050` on `CD19`) and cancel additive per-FOV label drift without empty-FOV cosine noise amplification, lifting both single-model and ensemble `min8`, `mean8`, and `HLA-DR` across 3 seeds.

## Plan
PRE-REGISTERED 2026-12-09 before any N137 code or GPU job.

### Mechanistic Diagnosis (from N134/N136 epoch curves, verified first-hand)
1. **Zero stochastic depth in timm ConvNeXt (`scripts/train_lf.py:505`):** `timm.create_model('convnext_base', ...)` defaults to `drop_path_rate = 0.0` (verified: `0` DropPath layers). Fine-tuning 89M parameters for 10 epochs with zero stochastic depth, zero LED dropout, and only `+-4 px` translation memorizes source-draw FOV/slide noise in epochs 7-10 across 6/6 control runs (`s0, s1, s2 x b10, b01`).
2. **Unused SSL 48-channel LED presence dropout:** `n110_ssl_cnxb_400` was pretrained with random LED channel dropout (`[24 data, 24 presence]`), yet fine-tuning always feeds `pres = 1` for all 24 channels, letting the encoder latch onto single-LED draw-shift shortcuts. Training-time random LED dropout (`--led-drop 0.2`, zeroing data + presence together, keeping >= 4 channels active) forces multi-LED redundancy and acts as an implicit test-time ensemble when all 24 channels are present at eval.
3. **N136 `fft_rad = 12` fix -> `fft_rad = 2` + gentle `slide_coral = 0.02`:** `rad=12` mixed cell-body wavelengths (`>= 10.7 px`); `rad=2` mixes ONLY flat-field illumination shading (`>= 64 px`), preserving 100% of cell morphology while removing slide lighting drift.
4. **N134 cosine noise-amplification fix -> pure within-FOV centered MSE (`--wf-cos 0.0`):** removing `0.5 * cosine_loss` prevents 20x noise amplification in empty rare-positive (`CD19`/`CD123`) FOVs while keeping exact additive FOV-offset cancellation; increasing `--fov-batch 32` (32 FOVs x 8 cells/FOV) doubles batch FOV diversity, with `--wf-gar 0.30`.

### Arms (3 seeds `s0, s1, s2` x 2 directions `b10, b01` = 12 runs, `--w-cls 0` on b01, `--ema 0.995`)
- **Paired 3-seed control (`ctrl_b400_3s`):** existing `s0, s1, s2` (`mean min8 = 0.4096 +- 0.0243`, `mean8 = 0.6602 +- 0.0011`, `HLA-DR = 0.4605 +- 0.0022`; `ctrl_ens3 min8 = 0.4280`, `mean8 = 0.6723`).
- **Arm A (`n137a_reg`, 6 runs):** `ConvNeXt-B400` plain MSE + `--timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995`.
- **Arm B (`n137b_reg_wfcmse`, 6 runs):** Arm A + pure within-FOV centered MSE (`--fov-batch 32 --wf-gar 0.30 --wf-cos 0.0`).

### Pre-registered Verdict Rules
- **PRIMARY (for best of Arm A / Arm B, 3-seed):**
  - 3-seed mean `min8 > 0.411` (`GOAL.md` bar = `0.376 + 2 * 0.0175`) AND 3-seed ensemble `min8 > 0.4280` (beats `ctrl_ens3`) AND 3-seed mean `mean8 >= ctrl_b400_3s (0.6602) + 0.005` AND `HLA-DR >= ctrl_b400_3s (0.4605) + 0.015`.
- **Secondary:** `Plain-5 + N137`, `Plain-5(cnxb4->N137)`, `E14-wcls0 + N137`, epoch 6->10 overfitting delta vs control, within-FOV `min8/mean8`, 3-seed SD, and legacy `GOAL`.
- **Kill:** BOTH Arm A and Arm B have 3-seed mean `mean8 <= 0.6602` AND `HLA-DR <= 0.4655`.
- **Compute:** 12 runs on 3 `dc-hwai` nodes (~25 min wall-clock, ~6 GPU-h total).
- **Novelty:** First combination of ConvNeXt stochastic depth, SSL-presence random LED channel dropout, flat-field-only (`rad=2`) cross-slide 2D-FFT style mixing, gentle same-tube CORAL, and cosine-free within-FOV centered MSE in BSCCM.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N137 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N137 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N137-slug/ + external absolute paths -->

## Next
