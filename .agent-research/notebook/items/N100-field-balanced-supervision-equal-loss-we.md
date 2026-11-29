# N100 · Field-balanced supervision: equal loss weight per (slide, FOV) per target vs cell-uniform, ResNet-50 both directions (N095 portfolio, module)

type: exp · date: 2026-11-29 · status: done
goal_effect: worse · scale: module · value: 0.6676

## Goal
N095 portfolio (module): more independent fields per unit of label budget (b01 has fewer fields per target).

## Plan
PRE-REGISTERED 2026-11-29 before any N100 run. New train_lf.py option --field-balance: every observed (cell, target) entry is
weighted by N_j / (F_j * n_fj), where n_fj = measured cells of target j in the cell's (slide, FOV), F_j = number of such fields and
N_j = measured cells of j in the training rows (mean weight 1 per target; each field contributes equal total weight). Training rows
only. Same recipe as n051_v10_base (seed 0); control = archived n051_v10_base (same seed, rows, steps). Both directions.
AMENDMENT 2026-11-29 (Codex red-team codex_rt/redteam.md #1, reproduced first-hand before any result: with the legacy per-batch
sum(w e^2)/sum(w) reduction singleton fields got .47 of an equal share vs 1.09 for fields >= 9 cells, b10 CD19, 20 simulated epochs;
dividing by the number of measured cells instead gives 1.006 / 1.000): the loss under --field-balance now divides by the measured count;
jobs 1491343/4 cancelled 6 min in, run dirs deleted, resubmitted 1491373/4. Minor findings noted: field map not in the resume
fingerprint (#4, targets file unchanged), restarts reseed the loader in both arms (#5).
PRIMARY: single-model GOAL >= control + .0054 (.6730 -> .6784). Kill: < control + .0027. If it passes: field-balanced composite
members and an E8 re-score (separately registered).

## Changes

## Evidence
Jobs 1491373 (b10), 1491374 (b01) (first submission 1491343/4 cancelled for the red-team fix), runs
/hnvme/workspace/v181bb10-bsccm/runs/n100_fb_<b10|b01>; scorer n100_score.py -> n100_scores.csv (per-target r).
GOAL: control n051_v10_base .6730 (b10 .6867, b01 .6592) vs field-balanced .6676 (b10 .6854, b01 .6498): delta -.0054.
Largest losses: CD19 -.047 (b01) / -.032 (b10), CD123 -.045 (b01); largest gain grp:CD45 b10 +.031, CD56 b01 +.010. Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal_2026-11-29_0929.png

## Outcome
KILLED (delta -.0054 < kill +.0027). Equal weight per field hurts the rare dim markers (CD19, CD123): their informative positives sit
in dense fields that the reweighting down-weights; the coverage deficit of b01 is not about field diversity of the labels.
<!-- then (registered projects with paper/): paper.sh si-add N100  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N100-slug/ + external absolute paths -->

## Next
