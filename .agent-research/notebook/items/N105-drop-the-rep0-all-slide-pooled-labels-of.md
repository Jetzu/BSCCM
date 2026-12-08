# N105 · Drop the rep0 'all'-slide pooled labels of draw 1 from b10 training (inductive label QC on the training side only; test labels unchanged)

type: exp · date: 2026-12-04 · status: done
goal_effect: worse · scale: knob · value: 0.6712

## Goal
Review N102 portfolio (knob). The draw-1 'all' replicate 0 has a within-slide label artefact on pooled targets (grp:CD45 .58 vs .88 on rep1).

## Plan
PRE-REGISTERED 2026-12-04 before any N105 run. targets_v5cx_v10_norep0.npz = targets_v5cx_v10.npz with the mask of the pooled targets
(grp:CD3/CD19/CD56, grp:CD45, grp:CD16; grp:CD123/HLA-DR/CD14 is already masked in draw 1) set False on cells of slide
'antibodies_all/batch_1/slide_replicate_0'. Training-side only: affects b10 (draw 1 = training draw); b01 is untouched (rep0 is its test
slide and keeps its labels). Run: n051_v10_base recipe, b10, seed 0, --targets targets_v5cx_v10_norep0.npz; scored on the ORIGINAL v10
labels. PRIMARY: b10 >= n051_v10_base b10 (.6867) + .0054. Kill: < +.0027. If it passes: retrain the E8 b10 members with the rep0 mask
(separately registered).

## Changes

## Evidence
Job 1545167 (runs/n105_norep0_b10; targets_v5cx_v10_norep0.npz: 13,675 rep0 cells x 3 pooled targets masked). Scored on original v10
(n105_scores.csv): b10 control .6867 vs norep0 .6832 (delta -.0035); pooled: grp:CD45 +.093, grp:CD3/CD19/CD56 -.056, grp:CD16 -.020.
GOAL with b01 unchanged: .6712 vs .6730. Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/b10-r-per-target_2026-12-04_1037.png

## Outcome
KILLED (-.0035 < +.0027). The seed-0 screen with rep0's pooled labels masked is killed; the per-target pattern (grp:CD45 +.093, grp:CD3/CD19/CD56 -.056,
grp:CD16 -.020) is one seed and does not show that masking cannot help (gate b430310db0b03b1e XF7/AF3).
<!-- then (registered projects with paper/): paper.sh si-add N105  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N105-slug/ + external absolute paths -->

## Next
