# N149 · All-5-dataset unified multi-corpus training with strict per-dataset held-out validation

type: exp · date: 2026-12-13 · status: open
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Test whether combining **all 5 available supervised label-free WBC datasets** on disk (BSCCM + S-BIAD452 + Cleanet A8 + BBBC045 + Guck RT-DC, initialized from 4-microscope SSL ConvNeXt backbones that also cover S-BIAD505) under per-dataset FiLM + residual lineage-prior calibration (`DatasetAdapter`), shared `ResMLPHead(512)` heads, and cosine-annealed external loss produces:
1. A stronger **multi-dataset generalist** across strictly held-out validation splits on **every** dataset (compared against matched single-dataset ConvNeXt-B baselines on each external held-out set and calibrated single-corpus BSCCM models), AND
2. Higher cross-draw **BSCCM marker alignment (`min8`) and 6-lineage classification (`bal_raw`, `macro_prauc`)** after Stage-2 target adaptation onto BSCCM alone.

## Plan
### Strict Held-Out Validation Splits (Zero Leakage, Inductive Only)
- **BSCCM:** Inductive cross-draw splits `b1to0` (train draw 1, val draw 0 split-2; SSL `*_ex0`) and `b0to1` (train draw 0, val draw 1 split-2; SSL `*_ex1`).
- **S-BIAD452:** Train `sample0,sample1` (221,040 cells, 2 donors); held-out val `sample2` (53,010 cells, unseen donor 3) — 9 surface markers + 5 lineages (GMM thresholds fitted strictly on `sample0,sample1`).
- **Cleanet A8:** Train 6 donors (`HD PBMC, HD BM 1, AML BM 1..4`, 43,918 cells); held-out val `HD BM 2` (5,215 cells, unseen healthy donor) — 7 overlapping BSCCM markers.
- **BBBC045:** Train 11 donors; held-out val `CRF130,CRF132` (18,314 cells total; 17,784 in active 4 lineages T, B, Mono, Neutro).
- **Guck RT-DC (`3zkvw`):** Train `split == 0` (16,060 active 6-lineage cells across 100 sessions); held-out val official `split == 1` (1,457 active 6-lineage cells: T, B, NK, Mono, Neutro, Baso/pDC).

### Arms & Compute Plan (~14 GPU-h on JURECA `dc-hwai`)
1. **Single-Dataset Baselines (`n149_ext_base`, 4 GPUs, `train_ext_single_baseline.py`):** Matched `ConvNeXt-B` (`n129_ssl_cnxb_mc200_ex0` BF-averaged 3-ch stem, `ResMLPHead(512)`, `lr=3e-4`, `enc_lr_mult=0.25`, `ema=0.999`, `bs=128`, 10 epochs) trained separately on `sbiad452`, `cleanet`, `bbbc045`, and `guck` (`seed=0`).
2. **Stage 1 — Unified All-5-Dataset Generalist (`ConvNeXt-B` 3 seeds + `ConvNeXt-L` 1 seed × `b1to0`/`b0to1`, 8 runs on 2 nodes):** Shared trunk (`n129_ssl_cnxb_mc200_ex{0|1}` / `n129_ssl_cnxl_mc150_ex{0|1}`), per-dataset 3-ch stems + `DatasetAdapter` (`dataset_film=1, dataset_film_l2=1e-3`), `ResMLPHead(512)`, BSCCM calibrated 6-lineage losses (`lineage_w=0.5, lin_la_tau=0.5, lin_compl_w=0.25, lineage_auc_w=0.15, lin_reg_auc_mult=0.5`), `w_cls=0.1` (`b1to0`) / `0.0` (`b0to1`), `ext_w=0.25, ext_lin_w=0.20, ext_cleanet_w=0.20, ext_lin_packs_w=0.20` with `cosine` annealing to `0.15`, `diag_tta=1`, `save_ext_eval=1`, `bs=128`, 10 epochs.
3. **Stage 2 — Target-Adapted BSCCM Fine-Tune (same 8 seeds/draws on 2 nodes):** Warm-started via `--init-trunk-from <stage1>/ckpt.pt` (EMA weights, inductive draw match verified), trained 5 epochs on BSCCM alone (`lr=1e-4, enc_lr_mult=0.25`, keeping `--dataset-film 1`).

### Pre-Registered Primary & Secondary Criteria
- **Primary (`GOAL.md`):** Beat current best single-model `min8` bar `0.4478` (`0.4128 + 2 * 0.0175`) on 3-seed `ConvNeXt-B` or Stage-2 Ensemble.
- **Secondary:** (a) Stage 1 generalist beats single-dataset baselines on `>= 3/4` external held-out validation sets while matching BSCCM single-corpus quality; (b) Stage 2 adapted or `N149+N148` ensemble sets new BSCCM `bal_raw > 0.6750` or `macro_prauc > 0.6950`.
- **Novelty:** First simultaneous 5-dataset (5-microscope) joint supervised training + evaluation suite across BSCCM, S-BIAD452, Cleanet, BBBC045, and Guck RT-DC with leak-free per-dataset FiLM calibration and two-stage BSCCM adaptation (`N128`/`N132`/`N146` only combined 2–3 datasets without residual MLP heads, FiLM adaptation, cosine annealing, or full 5-dataset held-out evaluation).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N149 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N149 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N149-slug/ + external absolute paths -->

## Next
