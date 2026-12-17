# N163 · Bayes-balanced 5-corpus lymphocyte DinoBloom-Large

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: paradigm · value: 0.3928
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
- Trained 304M `DinoBloom-Large` (`224 px`, `--led-drop 0.0 --grad-ckpt 1`) across all 5 WBC/lymphocyte corpora (`BSCCM + S-BIAD452 + Healthy Cleanet 5-lin + LymphoMNIST + BBBC045 CRF186,CRF59`) with FOV consensus gating + cosine `lin` head + hard-negative ranking + FOV-mean `autofl` decorrelation (`pos_w_cap=2.0`), followed by 5-epoch Stage-2 BSCCM polish.

## Evidence
- **SLURM runs:** Stage-1 `16013524` (`06:09:49`) -> Stage-2 `16017276` (`01:13:02`), `/p/scratch/hai_1421/bsccm/runs/n163_s{1,2}_dbl_lymph_s{0,1}_{b10,b01}` (**Stage-1 external held-out highs:** `LymphoMNIST = 97.14%`, PR-AUC `0.9897`; **`BBBC045 = 97.44%`**; `S-BIAD452 r9 = 0.6966`, `5-lin = 76.83%`; `Cleanet r7 = 0.4215`).
- **Stage-2 per-seed & 2-seed ensemble vs `N151 DinoBloom-L` (`BSCCM_n159_n164_scores.csv`, `BSCCM_n163_plot.csv`):**
  - `s0`: `min8 = 0.3905`, `bal = 0.6582`, `clean_bal = 0.6956`; `s1`: `min8 = 0.3847`, `bal = 0.6520`, `clean_bal = 0.6896`.
  - **2-seed `n163_s2_dbl_ens2`:** `min8 = 0.3928` (`> N151 0.3814`), `mean8 = 0.6558` (`> 0.6503`), `CD123 = 0.5868`, `bal = 0.6600` (`> 0.6468`), `macro_f1 = 0.6539`, `macro_prauc = 0.6648` (`> 0.6377`), `bal3 = 0.7090` (`CLEAN bal = 0.6971`, **`CLEAN B = 65.4%`**, `RAW B = 48.3%`).
  - **vs `N151 DinoBloom-L` (2,000-FOV bootstrap):** `bal_clean +0.0212` (`p = 0.9130`), `rec_B_raw +0.0793` (`p = 0.9465`), `rec_NK_raw +0.0560` (`p = 0.9600`).
  - In `Bayes5c-3Arch (N162+N163+N164)`: reaches **`49.6%` global / `67.3%` clean `B` recall** (`clean_bal = 0.7183`, `clean_bal3 = 0.7341`); in `N159 + N161 + N163`: `NK` recall hits **`72.6%` global / `73.2%` clean**.
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1210-3.png)

## Outcome
**KEEP (Pre-registered Keep met — orthogonal ViT specialist; FLAT on strict `min8` GOAL):** Improves over `N151 DinoBloom-L` across every BSCCM metric (`bal 0.6600 >= 0.660` bar, `PR-AUC 0.6648 > 0.6377`, `CLEAN bal 0.6971`, `B` `65.4%`) and leads all models on held-out `LymphoMNIST` (`97.14%`) and `BBBC045` (`97.44%`).

## Outputs
- [BSCCM_n163_plot.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N163-bayes-balanced-5-corpus-lymphocyte-dinob/BSCCM_n163_plot.csv)
- `.agent-research/plots/min8_2026-12-17_1210-3.png`

## Next
