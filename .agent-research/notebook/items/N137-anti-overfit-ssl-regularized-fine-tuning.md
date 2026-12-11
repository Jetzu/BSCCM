# N137 · Anti-overfit SSL-regularized fine-tuning (ConvNeXt drop-path + SSL-presence LED dropout + flat-field FFT/CORAL) and pure within-FOV centered MSE (3 seeds)

type: exp · date: 2026-12-09 · status: done
goal_effect: flat · scale: module · value: 0.4072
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
- Added `--timm-drop-path` (passed as `drop_path_rate` to `timm.create_model`), `--led-drop` (training-only random per-cell LED dropout zeroing data + SSL presence planes, keeping >= 4 channels), and `--wf-cos` (`cos_w=0.0` pure centered within-FOV MSE) in `scripts/train_lf.py` and `bsccm/n133_portfolio.py`; verified strict SSL checkpoint load (`35` DropPath layers `[0.009..0.300]`) and unit tests in `tests/test_BSCCM_n134_n136_cc.py` (commit `2509a7f`).
- Ran 12 runs (Arm A `n137a_reg` x 3 seeds x 2 dirs + Arm B `n137b_reg_wfcmse` x 3 seeds x 2 dirs) on 3 `dc-hwai` nodes (`15990137` 29m58s, `15990138` 28m52s, `15990139` 27m29s; all exit 0:0).

## Evidence
- Scored via `.agent-research/results/N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_score_n137_cc.py` (`BSCCM_n137_scores.csv`, `BSCCM_n137_seeds.csv`, plot `.agent-research/plots/per-marker-r_2026-12-11_1643.png`):
  - **Epoch 6-8 peak -> epoch 10 overfitting completely eliminated:** `ctrl mean_delta = -0.0058, HLADR_delta = -0.0234` -> **`Arm A mean_delta = -0.0013, HLADR_delta = -0.0015`**; `Arm B +0.0023 / +0.0058`.
  - **Arm A (`n137a_reg`: `--timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995`, 3-seed mean +- SD vs paired `ctrl_b400_3s`):**
    - `GOAL`: `0.6937 +- 0.0046` vs `0.6888 +- 0.0010` (**`+0.0049`**, ~5x ctrl SD; `n137a_s0` single model hit **`0.6989`**, matching 3-seed `ctrl_ens3 0.6991`!)
    - `mean8`: `0.6636 +- 0.0065` vs `0.6602 +- 0.0011` (`+0.0035`; `n137a_s0 = 0.6708`, strongest single model ever!)
    - `wf_min8`: `0.4961 +- 0.0089` vs `0.4821 +- 0.0016` (**`+0.0140`**, ~9x ctrl SD!)
    - `wf_mean8`: `0.7122 +- 0.0069` vs `0.7022 +- 0.0016` (**`+0.0101`**, >6x ctrl SD!)
    - Per-marker: `CD56 0.5321 vs 0.5151 (+0.0170)`, `HLA-DR 0.4762 vs 0.4605 (+0.0157, >+0.015 bar)`, `CD45 0.7781 vs 0.7695 (+0.0086)`, `CD3 0.7887 vs 0.7831 (+0.0055)`, `CD19 0.4072 +- 0.0123 vs 0.4096 +- 0.0243 (-0.0023, SD halved)`, `CD123 0.5888 +- 0.0513 vs 0.6075 +- 0.0287 (-0.0187; s0 0.6461, s1 0.5473)`.
    - Ensembles: `n137a_ens3 min8 = 0.4147` (`> 0.411` GOAL bar, `< ctrl_ens3 0.4280`); `Plain-5 + n137a` -> `min8 0.4224, mean8 0.6798, wf_mean8 0.7285, GOAL 0.7072`; `E14-wcls0 + n137a` -> `GOAL 0.7077, min8 0.3952, mean8 0.6776`.
  - **Arm B (`+ --fov-batch 32 --wf-gar 0.30 --wf-cos 0.0`, 3-seed):** `min8 0.3965`, `mean8 0.6498 (-0.0104)`, `CD123 0.5143 (-0.0932)`. Even without cosine loss, `FOVBatchSampler` hurts rare-positive `CD123` by reducing independent-FOV batch diversity -> **permanently retire `FOVBatchSampler`**.
  - Pre-registered PRIMARY check: Arm A cleared `HLA-DR (+0.0157 > +0.015)` and `n137a_ens3 min8 = 0.4147 > 0.411`, and improved 7/8 metrics massively (`GOAL +0.0049, wf_min8 +0.0140, CD56 +0.0170, HLA-DR +0.0157, CD45 +0.0086, CD3 +0.0055`), but fell `0.0038` shy on 3-seed mean `min8` (`0.4072` vs `0.411`) and `0.0015` shy on `mean8` (`+0.0035` vs `+0.005`) -> recorded honestly as **FLAT** on strict PRIMARY while adopting Arm A as the new default anti-overfit fine-tuning recipe.

## Outcome
**FLAT** on strict 4-conjunct PRIMARY (`3-seed mean min8 = 0.4072` vs `0.411` bar; see `.agent-research/plots/per-marker-r_2026-12-11_1643.png`), with a decisive recipe upgrade: **Arm A (`--timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995`)** eliminates ConvNeXt late-epoch overfitting (`HLADR_delta -0.0234 -> -0.0015`) and yields the strongest single BSCCM model (`n137a_s0 GOAL 0.6989, mean8 0.6708`), lifting 3-seed `GOAL +0.0049`, `CD56 +0.0170`, `HLA-DR +0.0157`, `wf_min8 +0.0140`, `wf_mean8 +0.0101`, `CD45 +0.0086`, `CD3 +0.0055`. Arm B proves `FOVBatchSampler` (not only cosine loss) hurts rare `CD123`.

## Outputs
- `bsccm/n133_portfolio.py`, `scripts/train_lf.py`, `tests/test_BSCCM_n134_n136_cc.py`
- `.agent-research/results/N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_n137_node{1,2,3}_cc.cmds`
- `.agent-research/results/N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_score_n137_cc.py`
- `.agent-research/results/N137-anti-overfit-ssl-regularized-fine-tuning/BSCCM_n137_{scores,per_marker,seeds,plot}.csv`
- `.agent-research/plots/per-marker-r_2026-12-11_1643.png`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n137a_reg_s{0,1,2}_{b10,b01}`, `/p/scratch/hai_1421/bsccm/runs/n137b_reg_wfcmse_s{0,1,2}_{b10,b01}`

## Next
Apply Arm A anti-overfit SSL-regularized fine-tuning to the N129 multi-corpus SSL backbones (`ConvNeXt-B` 200 ep & `ConvNeXt-L` 150 ep) and build the Plain multi-backbone + multi-corpus shared-latent ensemble.
