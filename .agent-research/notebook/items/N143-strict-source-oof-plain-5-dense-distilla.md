# N143 · Strict source-OOF Plain-5 dense distillation into single N137-A encoder and S-BIAD452 LODO check

type: exp · date: 2026-12-11 · status: done
goal_effect: flat · scale: paradigm · value: 0.4016
project: BSCCM

## Goal
Test whether dense 13-target consensus + clean source-OOF multi-architecture teacher distillation (WITHOUT in-sample FOV memorization or `tpfov`/`cytoland` `CD19` drag) closes the gap between single regularized `N137-A ConvNeXt-B400` and ensemble performance, AND test whether `N137-A` cross-donor regularization closes `S-BIAD452`'s cross-donor collapse (`0.92 -> 0.54` LODO).

## Plan
- **Part 1 — Strict Source-OOF `Plain-5` Teacher Distillation on BSCCM (3 seeds x 2 dirs):**
  - Unlike `N040`/`N108` (`ResNet50`/`ConvNeXt-S` distilling in-sample `E8`), build **strictly out-of-fold source predictions (`--holdout-split 0,1,2`)** from clean plain architectures (`convnext_base B400 + N137-A`, `convnext_large L200`, `resnet50 SSL`) — zero in-sample FOV leakage (`K033`) and zero `tpfov`/`cytoland` `CD19` drag (`K059`).
  - Train ONE regularized `N137-A ConvNeXt-B400` student (`3 seeds x 2 dirs`) with `--pseudo <oof_teachers> --pseudo-w 0.5` + best `N142` lineage head (`--lin-reg-auc-mult 0.0`).
  - Evaluate **SINGLE-SEED** student mean (`n=3`) against `n137a_reg_3s` (`GOAL 0.6937, mean8 0.6636, min8 0.4072`) and `n137a_s0` (`GOAL 0.6989, mean8 0.6708`).
- **Part 2 — `S-BIAD452` 3-Donor LODO Regularization Check (`BSCCM_train_ifc_decomp_cc.py`):**
  - Run paired `S-BIAD452` LODO (`sample1_early -> sample0/sample2`, `sample2_early -> sample0/sample1`) replacing bare `resnet50` (`0.451–0.540` cross-donor `macro_r`) with `convnext_base` + `N137-A` regularization (`DropPath 0.3, FFT rad=2, EMA 0.995`) + 8-subtype classification balanced accuracy.
- **Kill criterion:** If 3-seed single-student mean fails to beat `n137a_reg_3s` (`mean8 > 0.671` and `min8 >= 0.415`) AND `N137-A` fails to lift `S-BIAD452` LODO `macro_r > 0.60`, falsify sparse-1-of-8 distillation as the main bottleneck.

## Changes
- Wrapped out-of-fold (`--holdout-split`) teacher dump in `EMA.apply_to(model)` inside `scripts/train_lf.py` (`8f0dc5c`).
- Built strict 3-fold source-OOF multi-architecture teacher consensus (`convnext_base B400`, `convnext_large L200`, `resnet50 SSL`) strictly on source-draw cells via `.agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_merge_n143_oof_cc.py` -> `/p/scratch/hai_1421/bsccm/runs/n143_oof_teachers/n143_oof_teacher_{b10,b01}.npz`.
- Trained 3-seed single regularized `N137-A` + `N142-A` student (`BSCCM_jobs_student_n{1,2}_cc.txt`, `--pseudo-w 0.5`).
- Added S-BIAD452 3-donor LODO regularization & 5-lineage benchmark (`BSCCM_train_ifc_lodo_cc.py`, `BSCCM_score_n143_lodo_cc.py`).

## Evidence
- **SLURM jobs (all `COMPLETED`, exit `0:0`):**
  - Part 1 OOF teachers: `16000811`, `16000812`, `16000813` (`00:24:52`–`00:32:55`, exit `0:0`); merged finite arrays (`N = 269,283` b10, `N = 127,946` b01).
  - Part 1 Students (`n143_stud_s{0,1,2}_{b10,b01}`): `16000843`, `16000844` (`00:29:41` / `00:27:41`, exit `0:0`).
  - Part 2 S-BIAD452 LODO: `15996956` (`00:08:34`, exit `0:0`).
- **Part 1 results (`.agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_scores.csv`, `BSCCM_n143_seeds.csv`; plot `.agent-research/plots/min8_2026-12-13_0954.png`):**
  - `n143_stud_3s` single-student mean (`n = 3`): `min8 = 0.4016` (`s0 0.3944, s1 0.4135, s2 0.3968`; `ens3 0.4067`) vs `n137a_reg_3s` `0.4072` (kill bar `< 0.415`); `mean8 = 0.6592` (`ens3 0.6633`) vs `0.6636` (kill bar `<= 0.671`); `GOAL = 0.6910` (`ens3 0.6944`) vs `0.6937`; `CD123 = 0.5437` vs `0.5888`; `[lin]` `bal_raw = 0.6548` (vs `N142-A 0.6643`), `pair_mean = 0.9355`, `slide_ctrl = 0.0348`.
  - Cross-family ensemble `Plain-5 + n143 + n144`: `min8 = 0.4257`, `mean8 = 0.6801`, `GOAL = 0.7078`, `wf_mean8 = 0.7289`, `macro_prauc = 0.6905`.
- **Part 2 S-BIAD452 LODO (`BSCCM_n143_lodo_summary.csv`, `BSCCM_n143_lodo_per_marker.csv`):**
  - `cnxb_reg` (`DropPath 0.3, EMA 0.995`) lifts unseen-donor `r_other_donor` `0.4955 -> 0.5235` (`sample1_early 0.5400 -> 0.5874`, 7/9 markers improved) and `lin5_bal_other_donor` `0.5897 -> 0.6007`, yet remains `< 0.60` kill bar and `CD19` stays `0.2880` on dense clean 9-marker cells.

## Outcome
- **FLAT / Kill criterion triggered (`effect.sh N143 flat --value 0.4016 --scale paradigm`):** Neither strict source-OOF dense distillation (`min8 0.4016`, `mean8 0.6592`) nor `N137-A` regularization on dense `S-BIAD452` LODO (`r_other_donor 0.5235 < 0.60`, `CD19 0.2880`) clears the cross-donor `0.80` barrier, falsifying sparse 1-of-8 label sparsity as the sole bottleneck and pointing to genuine cross-donor/instrument biological variance.

## Outputs
- `.agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_{scores,seeds,pairs,confusion,plot}.csv`
- `.agent-research/results/N143-strict-source-oof-plain-5-dense-distilla/BSCCM_n143_lodo_{summary,per_marker}.csv`
- `.agent-research/plots/min8_2026-12-13_0954.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N143_cross_donor_lodo/`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N143_oof_distillation/`
- `/p/scratch/hai_1421/bsccm/runs/n143_oof_teachers/n143_oof_teacher_{b10,b01}.npz`

## Next
- Expand cross-donor training diversity (`N146` with 13-donor `BBBC045` + `Guck OSF 3zkvw`) and present `N141` Review #2 goal re-scoping recommendation.
