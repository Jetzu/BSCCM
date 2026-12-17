# N165 · Slide-safe lymphocyte SupCon and within-slide hard-neg contrast ConvNeXt-B

type: exp · date: 2026-12-17 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N165 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N165 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N165-slug/ + external absolute paths -->

## Next
