# N118 · LF-fluorescence registration audit + registered tight-aperture marker labels (label-side alignment; QC vs v10 with a mis-registered negative control; adoption = user re-base ruling)

type: analysis · date: 2026-12-08 · status: open
goal_effect: pending · scale: ?

## Goal

## Plan
PRE-REGISTERED 2026-12-08 18:26:41 CET (user 2026-12-08: "focus on improving the alignment between the labelfree images and the markers").
Facts: labels = the BSCCM authors' NMF-unmixed per-cell values (bsccm_sm.parquet *_model_unmixed), whose foreground is the sum over the circle
inscribed in the 128 x 128 crop (~128 px diameter, centre from qDPC blob finding; BSCCM paper S1.3) minus a slide-level LOWESS background;
a lymphocyte covers ~20-30 px -> background-model error is amplified ~ circle/cell area; fluorescence is offset from LF by a per-channel
instrument shift of ~0-7 px (N074 red-team, reproduced). A naive unregistered tight disk correlates poorly with v10 (scratch probe, CD19
R10 r -.28/-.04) -> registration first.
Steps (CPU; Codex writes scripts in codex/, Claude reviews and runs): (1) per (slide, fluorescence channel) translation between the LF cell
(qDPC phase) and the fluorescence image from bright antibody-positive cells; (2) per-cell LF cell mask (phase), shifted by the channel offset;
(3) per channel foreground = sum in the registered (dilated) mask, background = local annulus median x area (neighbour masks excluded);
(4) unmixing as the authors (2 spectra for single-antibody slides, 4 for 'all'), spectra from positive-minus-negative population means;
(5) asinh with the v10 per-marker cofactor rule; same per-slide normalisation as v5/v10.
QC (decided before results; GOAL cells = split 2 of both draws): new labels count as BETTER ALIGNED if for >= 3 of CD19, CD56, HLA-DR, CD3
in BOTH draws (a) the between-FOV share of label variance drops vs v10 and (b) the frozen all-19 ensemble's r with the new label exceeds its
r with v10 by >= .03, AND (c) a negative control built with the registration offset negated does NOT show (b). Report: per-target r, FOV
shares, split-half (pixel checkerboard) reliability, positive-negative separation within predicted lymphocytes.
Consequence: a GOAL label re-base needs a USER RULING (rule K030/N051: same model re-scored on both label sets, never counted as progress);
meanwhile the new labels may be used as TRAINING labels (separate pre-registered exp).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N118 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N118  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N118-slug/ + external absolute paths -->

## Next
