# N100 · Field-balanced supervision: equal loss weight per (slide, FOV) per target vs cell-uniform, ResNet-50 both directions (N095 portfolio, module)

type: exp · date: 2026-11-29 · status: open
goal_effect: pending · scale: module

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
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N100 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N100  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N100-slug/ + external absolute paths -->

## Next
