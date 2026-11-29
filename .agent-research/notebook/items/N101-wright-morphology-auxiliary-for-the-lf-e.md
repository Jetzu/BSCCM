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

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N101 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N101  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N101-slug/ + external absolute paths -->

## Next
