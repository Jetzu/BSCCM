# N101 · Wright-morphology auxiliary for the LF encoder: falsifier (true vs within-field shuffled LF<->Wright descriptor pairs) then auxiliary heads (N095 portfolio, paradigm)

type: exp · date: 2026-11-29 · status: open
goal_effect: pending · scale: paradigm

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

## Outcome
<!-- on close: bin/effect.sh N101 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N101  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N101-slug/ + external absolute paths -->

## Next
