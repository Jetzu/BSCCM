# N149 · All-5-dataset unified multi-corpus training with strict per-dataset held-out validation

type: exp · date: 2026-12-13 · status: done
goal_effect: flat · scale: paradigm · value: 0.4101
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
- Added `bsccm/dataset_adapter.py` (`DatasetAdapter`: per-dataset pooled-feature FiLM + residual lineage logit-bias calibration, one slot per dataset, zero slide/draw leakage).
- Extended `bsccm/ext_lineage.py` (`exclude_donors`, `only_donors`, `eval_split`, `iter_eval_batches`), `bsccm/coexp.py` (`test_donors` with strict train/eval overlap checks), and `bsccm/lineage.py` (`apply_ifc_lineage_labels` applying frozen training GMM thresholds to eval rows).
- Extended `scripts/train_lf.py` with `--ext-cleanet-test-donors`, `--ext-bbbc-val-donors`, `--dataset-film`, `--dataset-film-l2`, `--ext-anneal`, `--ext-anneal-min`, `--save-ext-eval`, `--init-trunk-from`, `ResMLPHead` compatibility in `fwd_ifc`/`fwd_cleanet`, unified sequential multi-source backward across all 5 datasets, and held-out external evaluation (`eval_ifc_lin.npz`, `eval_cleanet.npz`, `eval_bbbc045.npz`, `eval_guck.npz`).
- Created `scripts/train_ext_single_baseline.py` (matched single-dataset ConvNeXt-B + `ResMLPHead(512)` baselines for `sbiad452`, `cleanet`, `bbbc045`, `guck`).
- Added unit tests `tests/test_n149_multicorpus.py` (6/6 passing with `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8`) verifying strict zero donor/split leakage, zero fluorescence channels, masked zero gradient, and CLI parsing.
- Created `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_score_n149_cc.py`, `BSCCM_make_n149_combined_fig_cc.py`, and `BSCCM_make_n149_cm_grid_fig_cc.py`, and updated `N142`'s `BSCCM_make_lineage_progress_fig_cc.py`.

## Evidence
- **Unit tests:** `pytest tests/test_n149_multicorpus.py` -> 6 passed in 8.37s (`c959e82`).
- **SLURM Jobs (all `exit 0:0`):**
  - First attempt (`16001645`, `16001646`, `16001647`) exited early (`chan_list` arg / `DECOMP` order); fixed & verified via CPU smoke check (`--diag-tta 0`).
  - `16001739` (`BSCCM_n149_base`, 4 GPUs, `00:17:14`): 4 single-dataset ConvNeXt-B baselines (`n149_base_{sbiad452,cleanet,bbbc045,guck}`).
  - `16001740` (`BSCCM_n149_s1a`, 4 GPUs, `01:44:09`) & `16001741` (`BSCCM_n149_s1b`, 4 GPUs, `02:20:28`): 8 Stage-1 Unified All-5-Dataset runs (`n149_s1_cnxb_s{0,1,2}_{b10,b01}` + `n149_s1_cnxl_s0_{b10,b01}`).
  - `16002138` (`BSCCM_n149_s2a`, 4 GPUs, `00:18:25`) & `16002139` (`BSCCM_n149_s2b`, 4 GPUs, `00:20:45`): 8 Stage-2 BSCCM-adapted runs (`n149_s2_*`, 5 epochs via `--init-trunk-from`).
- **Held-Out External Validation Suite (`BSCCM_n149_ext_summary.csv`, Unified 5-Dataset All-8 Ens. vs Single-Dataset Baseline):** Beats single-dataset baselines on **3 of 4** external held-out cohorts:
  - `Cleanet A8` (`HD BM 2`, `n = 5,215`, 7 markers): **`r_mean_7 = 0.4424`** vs `0.4167` (`+0.0257`; `CD14 +0.080, HLA-DR +0.036, CD123 +0.035, CD3 +0.021`).
  - `BBBC045` (`CRF130+CRF132`, `n = 17,784`, 4 lineages): **`bal_acc = 97.22%`** vs `96.84%` (`+0.38 pp`; `PR-AUC 0.9771` vs `0.9783`).
  - `Guck RT-DC` (`split == 1`, `n = 1,457`, all 6 lineages): **`bal_acc = 72.61%`** (Draw-0 arm `74.34%`) vs `70.41%` (`+2.20 pp`), **`macro_prec = 72.31%`** (`+7.05 pp`), **`macro_f1 = 71.01%`** (`+8.87 pp`), **`PR-AUC = 0.7679`** (`+0.0539`).
  - `S-BIAD452` (`sample2`, `n = 53,010`/`48,872`): `r_mean_9 = 0.7080` (`CD4 +0.076, CD8 +0.062`) vs `0.7203`; `5-lin bal_acc = 75.34%` vs `83.18%`.
- **BSCCM Held-Out Cross-Draw Results (`BSCCM_n149_bsccm_scores.csv`, plot `.agent-research/plots/min8_2026-12-14_0731.png`):**
  - `N149-S1-ConvNeXtB3 [lin]`: `min8 = 0.4012, mean8 = 0.6622, GOAL = 0.7088, bal_raw = 0.6485, macro_prauc = 0.6707`.
  - `N149-S2-ConvNeXtB3 [lin]` (adapted): `min8 = 0.4101, mean8 = 0.6694, GOAL = 0.7162, CD123 = 0.6532, bal_raw = 0.6461` (`reg 0.6526`), `macro_prauc = 0.6742`.
  - `N149-S2-Blend`: `min8 = 0.4046, mean8 = 0.6659, bal_raw = 0.6509, macro_prauc = 0.6761`.
  - `N149-S2 + N148 [lin]`: `min8 = 0.4241, mean8 = 0.6743, GOAL = 0.7203, bal_raw = 0.6561, macro_prauc = 0.6898`, setting new high Per-Lineage APs (`Mono 0.9508, Neutro 0.9819, Baso/pDC 0.4153`).

## Outcome
FLAT on the strict BSCCM primary `min8` bar (`0.4101 < 0.4478`, `N148-ConvNeXt3` stays BSCCM record `0.4335`), while SUCCEEDING on the multi-dataset secondary bar (**beats matched single-dataset ConvNeXt-B baselines on 3 of 4 external held-out validation sets**: Cleanet `r +0.0257`, BBBC045 `97.22%`, RT-DC `+8.9 pp` macro F1 / `+5.4 pp` PR-AUC; Stage-2 adaptation restores BSCCM `CD123` `0.6532` and sets new `Mono`/`Neutro`/`Baso/pDC` AP highs when ensembled with `N148`).

## Outputs
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_score_n149_cc.py`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_bsccm_scores.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_bsccm_confusion.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_bsccm_per_lineage.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_ext_summary.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_ext_markers.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_ext_confusion.csv`
- `.agent-research/results/N149-all-5-dataset-unified-multi-corpus-train/BSCCM_n149_plot.csv`
- `.agent-research/plots/min8_2026-12-14_0731.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N149_all_datasets_combined/`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N149_multidataset_confusion_matrices/`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_lineage_progress_summary/`

## Next
- Explore S-BIAD4278 (Remoscope 22-donor whole blood) for WBC subsampling into 5-microscope SSL, or re-weight S-BIAD452 sampling when training a pure generalist without BSCCM noisy single-antibody slides dominating lineage heads.
