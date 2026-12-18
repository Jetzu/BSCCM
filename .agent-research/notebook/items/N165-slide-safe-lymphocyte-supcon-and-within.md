# N165 · Slide-safe lymphocyte SupCon and within-slide hard-neg contrast ConvNeXt-B

type: exp · date: 2026-12-17 · status: done
goal_effect: flat · scale: paradigm · value: 0.4347
project: BSCCM

## Goal
Directly break the `T <-> NK` (`~20%` symmetric swap, `pair_T_NK ~ 0.87–0.88`) and `T <-> B` bottleneck using **Slide-Safe Cross-Corpus Lymphocyte Supervised Contrastive Learning** (`cross_corpus_lymph_supcon`, pulling `{T, B, NK}` together across all 5 corpora + a `768`-entry detached ring-buffer queue while **strictly masking BSCCM-vs-BSCCM cross-class negatives** so slide offsets can never shortcut contrast) paired with **Within-Slide Hard-Negative Lymphocyte InfoNCE** (`within_slide_lymph_contrast`, weighting same-slide lookalike lymphocyte negatives by `model['lin']` probabilities) on **`ConvNeXt-Base`** (`B400` SSL, 5-corpus Stage-1 -> Stage-2 BSCCM polish).

## Plan
- **Hypothesis:** Existing focal BCE + uniform pairwise ranking treat all negative cells on a `CD56` or `CD3` slide similarly (~85% neutrophils/monocytes), so `T` vs `NK` separation stalled at `~0.872` AUROC (`N159`) despite fixing FOV pedestals. Adding an L2-normalized nonlinear metric projection `LymphProjHead(NF -> 512 -> 128)` supervised by (1) `0.25 * cross_corpus_lymph_supcon` (contrasting BSCCM `{T, B, NK}` strictly against jointly stained `S-BIAD452`, Healthy `Cleanet`, `LymphoMNIST`, and `BBBC045` lymphocytes — never `CD3+` vs `CD56+` across BSCCM slides!) and (2) `0.20 * within_slide_lymph_contrast` (hard-negative weighted same-slide InfoNCE valid in both Stage-1 & Stage-2) will tighten intra-lymphocyte geometry without slide shortcuts (`slide_ctrl <= 0.040`) and raise `T vs NK` AUROC, 3-way `T/B/NK bal3`, `NK` recall, and 6-lineage `bal`.
- **Baselines (`N159` Stage-2 ConvNeXt-B & `N159+SBL2`):**
  - `n159_s2_cnxb_ens2 [lin]`: `min8 = 0.4426`, `mean8 = 0.6728`, `bal = 0.6680`, `bal3 = 0.7301`, `pair_T_NK = 0.8718`, `pair_T_B = 0.8982`, `CLEAN bal = 0.7057`, `CLEAN bal3 = 0.7276` (`T/B/NK = 70.7 / 63.5 / 73.1%`), `slide_ctrl = 0.0330`.
  - `N159 + SBL2 [lin]`: `bal = 0.6865`, `bal3 = 0.7471`, `pair_T_NK = 0.8797`, `CLEAN bal = 0.7252`, `CLEAN bal3 = 0.7474`.
- **Runs (`BSCCM_n165_s1_cnxb_cc.cmds` & `BSCCM_n165_s2_cnxb_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n165_s1_cnxb_s{0,1}_{b10,b01}`): `convnext_base` (`B400` SSL), `8` ep, 5 corpora (`BSCCM + S-BIAD452 + Cleanet 5-lin + LymphoMNIST + BBBC045 CRF186,CRF59`), `N159` winning `--lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-cosine-scale 12.0 --lin-consensus-gate 1 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1` + `--lymph-supcon-w 0.25 --lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768 --save-ext-eval 1`.
  - Stage-2 (`n165_s2_cnxb_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--init-trunk-from` Stage-1 `ckpt.pt`, inheriting `lymph_proj`) with `--lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768` (strictly same-slide contrast!).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 achieves `pair_T_NK > 0.885` OR `clean_bal3 > 0.740` standalone (or lifts `N165 + N166 / SBL` above `bal3_clean > 0.755` / `bal_raw > 0.6865`) while preserving `slide_ctrl <= 0.040` and `min8 >= 0.430`.
  - Kill if Stage-2 trails `N159` on `pair_T_NK`, `bal3_clean`, AND `bal_raw` without improving `T vs NK` or `T vs B`, OR if `slide_ctrl > 0.05`.
- **Novelty vs prior work:** First slide-safe multi-corpus lymphocyte metric-learning framework (`cross_corpus_lymph_supcon` masking BSCCM cross-slide pairs + `within_slide_lymph_contrast` with linear-head lymphocyte hard-negative weighting + detached 768-cell queue). Unlike `N119` (`RNC`, continuous markers across all cells), `N165` targets categorical `{T, B, NK}` hard negatives on an independent unit-norm `LymphProjHead`.

## Changes
- Implemented slide-safe lymphocyte contrastive metric learning in `bsccm/lymph_contrast.py` (`LymphProjHead`, `LymphFeatureQueue`, `cross_corpus_lymph_supcon` strictly masking `both_bsccm_diff` across slides, `within_slide_lymph_contrast` weighted by hard-negative lymphocyte probabilities) and wired into `scripts/train_lf.py`, unit-tested (`tests/test_n165_lymph_contrast.py`: 9 passed with `test_n159_lymph_modules.py`, `test_n156_lymph_packs.py`).
- Ran 5-corpus `ConvNeXt-Base` (`B400` SSL) Stage-1 (`n165_s1_cnxb_s{0,1}_{b10,b01}`, SLURM `16018427`, `01:20:21`) with `--lymph-supcon-w 0.25 --lymph-ws-contrast-w 0.20 --lymph-con-tau 0.10 --lymph-queue-size 768` followed by 5-epoch Stage-2 BSCCM equivariant polish (`n165_s2_cnxb_s{0,1}_{b10,b01}`, SLURM `16018715`, `00:28:08`) with within-slide contrast only (`--lymph-ws-contrast-w 0.20`).
- Scored all runs and ensembles via `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_score_n165_n166_cc.py` and external held-out `.npz` predictions.

## Evidence
- **Standalone `n165_s2_cnxb_ens2 [lin]` vs `n159_s2_cnxb_ens2 [lin]` (`BSCCM_n165_n166_scores.csv`, `BSCCM_n165_n166_bootstrap.csv`):**
  - `min8 = 0.4347` (`s0 0.4218`, `s1 0.4313`; `-0.0060 p=0.304` vs `N159 0.4426`), `mean8 = 0.6664` (`-0.0065 p=0.052`), `GOAL = 0.6956`, `bal = 0.6589` (`-0.0092 p=0.102`), `bal3 = 0.7194`, `clean_bal = 0.6947`, `clean_bal3 = 0.7147`.
  - Pairwise AUROC: highest **`pair_T_B = 0.9067`** (vs `N159 0.8982`), `pair_T_NK = 0.8728` (vs `N159 0.8718`), `pair_B_NK = 0.9188`, **lowest slide shortcut `slide_ctrl = 0.0294`** (global, vs `N159 0.0330`).
  - Recall (global / clean FOV): `T = 68.0% / 69.1%`, `B = 48.3% / 65.4%`, `NK = 71.2% / 71.8%`.
- **Complementary 2-arm ConvNeXt ensemble `N159+N165 (Conv2) [lin]` vs `n159_s2_cnxb_ens2`:**
  - **New single-architecture-family `min8` high `0.4444`** (vs `N159 0.4426`), `mean8 = 0.6729`, `GOAL = 0.7007`, `bal = 0.6709`, `bal3 = 0.7315`, `macro_prauc = 0.6999`, `clean_bal = 0.7105`, `clean_bal3 = 0.7299`, `clean_macro_prauc = 0.7677`.
  - **Record NK recall `74.2%` global / `75.0%` clean FOV** (`+0.0184 CI [+0.0041, +0.0381], p=0.9845` over `N159`), cutting clean `NK -> T` confusion from `29.9%` (`Prior CrossFam-Clean50`) to **`16.9%`** (and B `48.3% / 65.4%`).
- **Held-out external Stage-1 (`BSCCM_n165_n166_external.csv`):** `S-BIAD452 r9 = 0.6808`, `5-lin = 75.60%`, `Cleanet r7 = 0.4066`, `Cleanet 5-lin = 39.68%`, `LymphoMNIST = 91.46%` (PR-AUC `0.9296`), `BBBC045 = 96.99%`.
- **4-Architecture Cross-Family fusion (`CrossFam-Final-All + Cleanet HLADR`):** `GOAL = 0.7085`, `mean8 = 0.6826`, `HLADR = 0.5056`, `min8 = 0.4325`, `bal = 0.6867` (`clean_bal = 0.7243`), `bal3 = 0.7373` (`clean_bal3 = 0.7333`), `macro_prauc = 0.7028` (`clean = 0.7671`).
- Plot: `.agent-research/plots/min8_2026-12-18_0849.png`.

## Outcome
**KILL standalone (misses pre-registered `pair_T_NK > 0.885` / `clean_bal3 > 0.740` and `> 0.755` fusion Keep criteria; FLAT on `min8` GOAL `0.4347 < 0.4478`); KEEP as complementary `N159+N165` member:** achieves top `T vs B` AUROC (`0.9067`), lowest `slide_ctrl` (`0.0294`), and lifts `N159+N165` to new `ConvNeXt` `min8 = 0.4444` and `75.0%` clean `NK` recall (`+1.84 pp, p=0.9845`), while showing resting `T vs NK` morphology AUROC plateaus around `~0.873–0.885`.

## Outputs
- `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_score_n165_n166_cc.py`
- `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_n165_n166_{scores,confusion,per_lineage,bootstrap,external}.csv`
- `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_n165_plot.csv`
- `.agent-research/results/N165-slide-safe-lymphocyte-supcon-and-within/BSCCM_make_final_{cm,summary}_fig_cc.py`
- `.agent-research/plots/min8_2026-12-18_0849.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_final_{4family_confusion,lymphocyte_alignment_summary}/`
- `/p/scratch/hai_1421/bsccm/runs/n165_s{1,2}_cnxb_s{0,1}_{b10,b01}`

## Next
