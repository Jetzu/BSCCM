# N163 · Bayes-balanced 5-corpus lymphocyte DinoBloom-Large

type: exp · date: 2026-12-15 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Equip the self-supervised pathology/hematology **`DinoBloom-Large` (304M ViT-Large, `224 px`)** foundation encoder with our Bayes-balanced 5-corpus lymphocyte-focused training stack (`BSCCM` consensus gates + `S-BIAD452` + Healthy `Cleanet A8` 5-lineage + `LymphoMNIST` + 11-donor `BBBC045`, `--lin-pos-w-cap 2.0 --lin-la-tau 1.0 --lin-cosine-scale 12.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1`), followed by 5-epoch Stage-2 BSCCM equivariant polish, to add a second independent 304M ViT foundation family to our Cross-Family Super-Ensemble.

## Plan
- **Hypothesis:** In `N151`, `DinoBloom-L` already showed low residual correlation against both `ConvNeXt` (`~0.88–0.90`) and `SuperBloom-L` despite lacking multi-corpus lymphocyte training, FOV consensus gating, or calibrated cosine heads. Training `DinoBloom-L` natively across all 5 WBC/lymphocyte corpora and polishing on BSCCM will yield an orthogonal ViT specialist for `T/B/NK` and `Baso/pDC` and lift the 4-family ensemble (`ConvNeXt-B` + `ConvNeXt-L` + `SuperBloom-L` + `DinoBloom-L`).
- **Baselines (`N151 DinoBloom-L` & `N159+SBL2`):**
  - `n151_dbl_ens2 [lin]`: `min8 = 0.4150` (`[reg]` `CD123 = 0.59`), `bal_raw ~ 0.64–0.65`.
  - Current best ensemble (`N159+SBL2 [lin]`): `min8 = 0.4392`, `mean8 = 0.6804`, `bal_raw = 0.6865`, `CLEAN bal6 = 0.7252`, `bal3 = 0.7474`, `macro_prauc = 0.7002`.
- **Runs (`BSCCM_n163_s1_dbl_cc.cmds` & `BSCCM_n163_s2_dbl_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n163_s1_dbl_lymph_s{0,1}_{b10,b01}`): `dinobloom_l`, `6` ep, `--bs 128 --lr 5e-4 --enc-lr-mult 0.1 --drop-path 0.15 --led-drop 0.0 --grad-ckpt 1 --lin-pos-w-cap 2.0 --lin-la-tau 1.0 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --ext-lin-packs lymphomnist,bbbc045 --ext-bbbc-val-donors CRF186,CRF59 --ext-lin-packs-w 0.35` + `S-BIAD452` + Healthy `Cleanet` + `--dataset-film 1 --save-ext-eval 1`.
  - Stage-2 (`n163_s2_dbl_lymph_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--lr 1e-4 --enc-lr-mult 0.25 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --grad-ckpt 1 --lin-pos-w-cap 2.0 --lin-la-tau 1.0`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 substantially improves over `N151 DinoBloom-L` on 6-lineage classification (`bal_raw >= 0.660` or `macro_prauc >= 0.685`) OR lifts the 4-family ensemble above `N159+SBL2` (`bal_raw > 0.6865` / `CLEAN bal6 > 0.7252` / `macro_prauc > 0.7002`).
  - Kill if Stage-2 trails `N153` (`bal_raw < 0.638` and `min8 < 0.37`) or fails to add any ensemble gain over `N159+N161+N162+N164`.
- **Novelty vs prior work:** First 5-corpus (`BSCCM + S-BIAD452 + Cleanet A8 + LymphoMNIST + BBBC045`) lymphocyte supervision of the 304M `DinoBloom-Large` backbone with Bayes-balanced FOV consensus gates and cosine-weight calibration.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N163 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N163 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N163-slug/ + external absolute paths -->

## Next
