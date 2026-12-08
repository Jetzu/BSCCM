# N107 · Normalisation caveat (gate XF1): re-score n051_v10_base with test slides normalised by source-draw statistics only (no per-slide test-background calibration); GOAL sensitivity

type: analysis · date: 2026-12-04 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal
Gate XF1 (12-04): LED normalisation (N005) calibrates every slide, test slides included, from its own background pixels (no labels); s_c
uses cells of all slides. Quantify how much the GOAL depends on that test-time calibration.

## Plan
PRE-REGISTERED 2026-12-04 before the runs. n107_altnorm.py: per direction, test-draw slides get the mean source-draw slide_scale and
s_c is recomputed on 2000 source-draw cells (test-slide scale ratios differ by up to 51 % / 107 %; s_c by <= 3.4 %). Eval-only: the
archived n051_v10_base checkpoints re-run with --dump-features on a copy (n107_dump.py patches GPUNorm), scored on v10 GOAL cells.
Report: GOAL per direction, original vs source-only normalisation. Interpretation: |delta| < .005 -> caveat negligible; larger -> the
record depends on test-slide background calibration (a deployment needs per-slide calibration, which uses unlabelled test pixels).

## Changes

## Evidence
Job 1545954 (eval-only dumps runs/n107_altnorm_n051_<d>, archived n051_v10_base checkpoints, patched GPUNorm). n107_scores.csv:
original GOAL .6730 (b10 .6867, b01 .6592) vs source-only normalisation .6662 (b10 .6811, b01 .6514): delta -.0068.
Largest per-target changes: HLA-DR b10 -.068, grp:CD3/CD19/CD56 b10 -.053, grp:CD45 b10 +.053, CD123 b01 -.034. Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal-per-direction_2026-12-04_1223.png

## Outcome
A frozen single model (trained with the N005 normalisation) loses .0068 GOAL when, at inference only, the test slides' per-slide scales
are replaced by the source-draw mean AND the global s_c is recomputed from source cells (a joint swap; gate 6547a227 XF3, reproduced
by reading n107_altnorm.py / n107_dump.py). This is a sensitivity of an already-trained model to its input normalisation; it does not
isolate the value of per-slide test calibration (no slide-scale-only arm) and does not show what a model trained source-only would lose
(no retrained arm). Every GOAL number since N005 uses per-slide scales fitted on each slide's own background pixels (no labels), test
slides included -> disclose; whether that is allowed under the inductive rule stays a USER RULING. Measurement only (n/a).
<!-- then (registered projects with paper/): paper.sh si-add N107  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N107-slug/ + external absolute paths -->

## Next
