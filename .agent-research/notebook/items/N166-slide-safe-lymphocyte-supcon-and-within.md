# N166 · Slide-safe lymphocyte SupCon and within-slide hard-neg contrast SuperBloom-L

type: exp · date: 2026-12-17 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Pair **`SuperBloom-L` (304M hematology ViT-Large, `224 px`)** with our **Slide-Safe Cross-Corpus & Within-Slide Hard-Negative Lymphocyte Contrastive stack (`N165` recipe)** across all 5 WBC/lymphocyte corpora (`BSCCM + S-BIAD452 + Healthy Cleanet + LymphoMNIST + BBBC045`), followed by 5-epoch Stage-2 BSCCM equivariant polish, to lift ViT-family `T vs NK` and `T vs B` discrimination and fuse with `N165` (`ConvNeXt-B` Contrastive) in a contrastive Cross-Family Super-Ensemble.

## Plan
- **Hypothesis:** `N161` showed that adding multi-corpus classification onto `SuperBloom-L` jumped `B` recall (`53.2% -> 63.5%` clean) and `NK` (`58.4% -> 72.2%` clean), yet `pair_T_NK` stayed at `0.8572` (below `ConvNeXt` `0.8718`), limiting `T` recall (`63.5%`). Equipping `SuperBloom-L` with `cross_corpus_lymph_supcon` (using external `T/B/NK` + `768`-cell queue so BSCCM single-antibody slides never shortcut contrast) and hard-negative weighted `within_slide_lymph_contrast` on the `N159` `--lin-pos-w-cap 35.0 --lin-la-tau 1.0` balance + `BBBC045` will sharpen ViT lymphocyte morphology features (`pair_T_NK`, `pair_T_B`, `bal3`) and deliver a stronger Cross-Family fusion with `N165`.
- **Baselines (`N161` Stage-2 SuperBloom-L & `N159+SBL2`):**
  - `n161_s2_sbl_ens2 [lin]`: `min8 = 0.3721`, `mean8 = 0.6521`, `bal = 0.6549`, `bal3 = 0.7145`, `pair_T_B = 0.8533`, `pair_T_NK = 0.8572`, `CLEAN bal = 0.6834`, `CLEAN bal3 = 0.7024`, `slide_ctrl = 0.0384`.
  - `N159 + SBL2 [lin]`: `bal = 0.6865`, `CLEAN bal = 0.7252`, `CLEAN bal3 = 0.7474`.
- **Runs (`BSCCM_n166_s1_sbl_cc.cmds` & `BSCCM_n166_s2_sbl_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n166_s1_sbl_s{0,1}_{b10,b01}`): `superbloom_l`, `6` ep, `--bs 128 --lr 5e-4 --enc-lr-mult 0.1 --drop-path 0.15 --led-drop 0.0 --grad-ckpt 1`, 5 corpora (`BSCCM + S-BIAD452 + Cleanet 5-lin + LymphoMNIST + BBBC045`), `--lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-cosine-scale 12.0 --lin-consensus-gate 1 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --lymph-supcon-w 0.25 --lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768 --save-ext-eval 1`.
  - Stage-2 (`n166_s2_sbl_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--init-trunk-from` Stage-1 `ckpt.pt`, `--lr 1e-4 --enc-lr-mult 0.25 --led-drop 0.0 --grad-ckpt 1 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 improves over `N161` on `pair_T_NK` (`> 0.865`) or `bal3_clean` (`> 0.715`) or `bal_raw` (`> 0.660`), OR lifts the Cross-Family ensemble above `bal3_clean > 0.755` / `bal_raw > 0.6865` with `slide_ctrl <= 0.042`.
  - Kill if Stage-2 falls below `N161` on both `bal_raw` (`< 0.650`) and `bal3` (`< 0.700`), OR collapses `CD123 < 0.50`.
- **Novelty vs prior work:** First joint multi-corpus supervised contrastive + hard-negative within-slide metric learning on the 304M hematology `SuperBloom-L` ViT foundation encoder.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N166 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N166 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N166-slug/ + external absolute paths -->

## Next
