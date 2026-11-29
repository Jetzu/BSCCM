# N101 · Wright-morphology auxiliary for the LF encoder: falsifier (true vs within-field shuffled LF<->Wright descriptor pairs) then auxiliary heads (N095 portfolio, paradigm)

type: exp · date: 2026-11-29 · status: done
goal_effect: worse · scale: paradigm · value: 0.6657

## Goal
N095 portfolio (paradigm): a new training signal - Wright-stain morphology of the same cells - for the LF encoder.

## Plan
PRE-REGISTERED 2026-11-29 before any N101 analysis. Step 1 (falsifier, 0 GPU-h, CPU): on the source draw's Wright-paired cells
(hist_row >= 0), compute continuous Wright descriptors (nucleus area, nucleus/cell area ratio, nuclear lobulation (convex-hull
solidity), cytoplasm granularity (texture energy)) from the registered Giemsa crops; predict each from frozen n051 LF features with
ridge, FOV-grouped CV; compare true pairs with LF features shuffled WITHIN field. Continue only if the mean CV r of true pairs exceeds
the within-field shuffle by >= .10 on >= 2 descriptors. Step 2 (if passed, separately pre-registered): auxiliary descriptor heads
during LF->marker fine-tuning (GS cells are excluded from marker training/eval already), single-model screen vs n051_v10_base.
Kill at step 1.
STEP 2 PRE-REGISTERED 2026-11-29 (after step 1, before any step-2 run): train_lf.py --morph-aux FILE --morph-w W adds a linear head on
the pooled features predicting the 4 standardised Wright descriptors (log for area and texture, z-scored on training-draw GS cells);
the aux loss uses ONLY Wright-paired cells of the TRAINING draw (they carry no marker labels and stay out of the marker loss and of
evaluation); W = 0.5; everything else = n051_v10_base recipe, seed 0, both directions. Control = archived n051_v10_base (.6730).
PRIMARY: single-model GOAL >= .6784 (+2 x noise). Secondary: per-target r (expect lymphocyte subsets CD19/CD56/CD3), N097 T-vs-B
AUROC. Kill: < .6757 (+1 x noise). Caveat: frozen features already predict the descriptors (r .51-.86), so the head may add little.

## Changes

## Evidence
STEP 1 (jobs 1491377 extraction, 1491379 probe; Codex-written, Claude-reviewed: preprocessing = train_lf.py prep/fwd, encoders that
excluded each draw, field-disjoint folds, within-field shuffles on both sides): PASSED 4/4 (bar: >= 2 with true - shuffle >= .10).
CV r true vs within-field shuffle (mean of draws): nucleus area .861 vs .256; nucleus/cell ratio .509 vs .160; solidity .526 vs .150;
cytoplasm texture .605 vs .201 (draw 0 / draw 1 similar; 31 % of shuffled pairs stay paired -> conservative). results/N101-*/probe/.
STEP 2 (jobs 1491438/1491439; --morph-aux Codex-written, Claude red-team passed; runs /hnvme/.../runs/n101_morph_<d>; n101_score.py):
GOAL control .6730 (b10 .6867, b01 .6592) vs morphology aux .6657 (b10 .6674, b01 .6640): delta -.0073 -> KILL.
Direction split: b01 (aux = 10,015 draw-0 Wright cells, 2 slides) +.0048 with the rare markers up (CD123 +.056, CD19 +.039);
b10 (aux = 5,697 draw-1 Wright cells over 19 slides) -.0193 (grp:CD45 -.083, CD56 -.050, HLA-DR -.028). Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal_2026-11-29_0942-2.png

## Outcome
Step 1 PASSED (LF carries same-cell Wright morphology), step 2 KILLED (-.0073). Morphology supervision helps the rare markers where
the Wright cohort is large and homogeneous (b01) but hurts strongly in b10; the frozen features already encode the descriptors
(r .51-.86), so the head mostly redirects capacity. Open lead (not a claim): the b01 rare-marker gain; a weight/cohort ablation
(morph_w .1, draw-0 cohort only) would be the cheapest follow-up.
<!-- then (registered projects with paper/): paper.sh si-add N101  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N101-slug/ + external absolute paths -->

## Next
