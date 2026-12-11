# N143 · Strict source-OOF Plain-5 dense distillation into single N137-A encoder and S-BIAD452 LODO check

type: exp · date: 2026-12-11 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N143 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N143 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N143-slug/ + external absolute paths -->

## Next
