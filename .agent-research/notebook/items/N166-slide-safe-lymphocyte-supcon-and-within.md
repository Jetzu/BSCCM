# N166 · Slide-safe lymphocyte SupCon and within-slide hard-neg contrast SuperBloom-L

type: exp · date: 2026-12-17 · status: done
goal_effect: flat · scale: paradigm · value: 0.3584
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
- Equipped 304M `SuperBloom-Large` (`224 px`, `--led-drop 0.0 --grad-ckpt 1`) with the `N165` slide-safe cross-corpus supervised (`--lymph-supcon-w 0.25`) + within-slide hard-negative (`--lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768`) lymphocyte contrastive learning stack on all 5 WBC corpora (`BSCCM + S-BIAD452 + Cleanet 5-lin + LymphoMNIST + BBBC045`).
- Executed Stage-1 (`n166_s1_sbl_s{0,1}_{b10,b01}`, SLURM `16018428`, `07:10:09`) and 5-epoch Stage-2 BSCCM equivariant polish (`n166_s2_sbl_s{0,1}_{b10,b01}`, SLURM `16020325`, `01:42:54`, `--lymph-ws-contrast-w 0.20`).
- Scored via `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_score_n165_n166_cc.py` alongside `N165`.

## Evidence
- **Standalone `n166_s2_sbl_ens2 [lin]` vs `n161_s2_sbl_ens2 [lin]` and `n153_s2_sbl_ens2 [lin]` (`BSCCM_n165_n166_scores.csv`, `BSCCM_n165_n166_bootstrap.csv`):**
  - `min8 = 0.3584` (`s0 0.3455`, `s1 0.3535`; `-0.0134 p=0.121` vs `N161 0.3721`), `mean8 = 0.6455` (`-0.0063 p=0.013` vs `N161`), `CD123 = 0.5422` (`> 0.50` floor), `GOAL = 0.6765`.
  - Classification: `bal = 0.6493` (`-0.0051` vs `N161 0.6549`), `bal3 = 0.6971` (`-0.0170 p=0.045` vs `N161 0.7145`), `clean_bal = 0.6864` (`+0.0030 p=0.638` vs `N161`), `clean_bal3 = 0.6965`, `rec_B = 47.1% / 63.5%`, `rec_NK = 68.0% / 69.9%` (`+9.25 pp p=0.9975` vs `N153`, `-3.71 pp p=0.0025` vs `N161`).
  - `pair_T_B = 0.8513`, `pair_T_NK = 0.8504`, `slide_ctrl = 0.0353` (reduced vs `N161 0.0384`).
- **Held-out external Stage-1 (`BSCCM_n165_n166_external.csv`):** `S-BIAD452 r9 = 0.6623`, `5-lin = 73.89%`, `Cleanet r7 = 0.4396`, `Cleanet 5-lin = 41.04%`, `LymphoMNIST = 96.70%` (PR-AUC `0.9844`), `BBBC045 = 96.62%`.
- **Contrastive Cross-Family ensemble (`Lymph-Contrast-4Arch [lin]`):** `min8 = 0.4324`, `bal = 0.6786`, `bal3 = 0.7353`, `clean_bal = 0.7167`, `clean_bal3 = 0.7336` (`+5.14 pp p=0.971` vs `Prior CrossFam-Clean50`; `NK +6.99 pp p=0.995`).
- Plot: `.agent-research/plots/min8_2026-12-18_0849-2.png`.

## Outcome
**KILL (triggers pre-registered Kill criterion vs `N161`):** `n166_s2_sbl_ens2` falls below `N161` on both `bal_raw` (`0.6493 < 0.650`) and `bal3` (`0.6971 < 0.700`), and drops `min8` (`0.3584 < 0.3721`), `mean8` (`-0.0063 p=0.013`), and `NK` recall (`-3.71 pp p=0.0025`). Adding `0.25/0.20` lymphocyte contrast on `SuperBloom-L` reduces slide shortcut (`0.0384 -> 0.0353`) but over-constrains fine marker regression (`CD19`, `CD56`, `CD123`) relative to `N161`.

## Outputs
- `.agent-research/results/N166-slide-safe-lymphocyte-supcon-and-within/BSCCM_n166_plot.csv`
- `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_n165_n166_{scores,confusion,per_lineage,bootstrap,external}.csv`
- `.agent-research/plots/min8_2026-12-18_0849-2.png`
- `/p/scratch/hai_1421/bsccm/runs/n166_s{1,2}_sbl_s{0,1}_{b10,b01}`

## Next
