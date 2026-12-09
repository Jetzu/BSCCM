# N126 · Label-reliability ceiling per GOAL target: null-label variance on unstained slides through the v10 extraction + per-slide error decomposition (is .80 reachable on this metric?)

type: analysis · date: 2026-12-09 · status: open
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Decide whether the user's raised target (GOAL .80; best E14 .70325, N110) is reachable on the current v10 labels: measure per GOAL
target the share of label variance that is measurement noise (null-label variance on unstained cells pushed through the label
extraction) and decompose E14's error per slide / FOV (N125 red-team I4/I5, assumptions addendum (a)).

## Plan
Written 2026-12-09 BEFORE any result was computed. Code: results/N126-*/BSCCM_reliability_ceiling_cc.py (part a+c),
BSCCM_e14_slide_decomp_cc.py (part b). CPU, login node (aggregates only; no zarr pass needed, see a1).
(a) Null-label reliability per target t x test draw d (b10 -> draw 0, b01 -> draw 1).
 a1 Extraction = the label's own: per-cell aggregates in bsccm_sm.parquet, xs_c = (Fluor_c_total_raw - Fluor_c_background_lowess) /
    Fluor_c_shading (N064 verified these aggregates reproduce the zarr pixels within 5.7e-5 counts). Single markers: authors'
    single-antibody unmixing re-implemented as the N039 recovered clipped-affine map per marker x draw
    (N039 codex/unmixing_maps.json: x = max(floor, xs.coef[:6] + coef[6])). Pooled grp:* targets: the authors' full_model_unmixed
    is released for unstained cells too -> used directly (no re-implementation).
 a2 Curation replay (v10): single x -> asinh(x/cof) (cof 150 CD45/CD16, 500 others), z with the stained slide's clean split-0 mean/sd;
    grp: asinh((x-med_unst)/mad_unst), z with 'all' cal stats, then the v5 per-slide robust z (draw 1: per stained replicate slide).
    Detrend: v10 subtracts a FOV-cross-fitted HGB position trend (make_targets_v4 xfit); for null cells the same procedure is refitted
    on each unstained slide (5 FOV folds, keep only if out-of-fold variance drops > 1 %). Sensitivity: no detrend on the null.
 a3 VALIDATION (gate): on stained GOAL eval cells (split 2) r(reconstructed label, v10 Y) per target x draw, reconstructed label =
    my extraction + curation + the frozen v10 trend (Y_v3 - Y_v4). Pass if r >= .9 for all; otherwise report the ceiling as approximate.
 a4 Null cells: all cells of the unstained slides of the test draw (draw 0: antibodies_unstained/batch_0/rep0; draw 1: batch_1 rep0+rep1).
    reliability R_t,d = 1 - var(null_t,d)/var(Y_t,d on the eval cells), ceiling r_max = sqrt(max(R,0)).
    Sensitivity: (i) null from split-2 unstained cells only; (ii) delta-method noise propagated through asinh at each stained cell's
    raw value with the unclipped raw null variance (dim-vs-bright nonlinearity); (iii) per unstained replicate in draw 1.
 a5 Is the null LF-predictable? E14 predictions exist for unstained eval cells (eval_preds G include unstained): r(E14 head t, null t)
    on unstained split-2 cells. |r| > .2 -> part of the 'noise' is image-predictable, ceiling is then a lower bound for that target.
 Read: r_max is an UPPER bound on the reachable r (additive background/unmixing/autofluorescence-residual noise only; staining
 amount, multiplicative and bright-neighbour spill errors are invisible to unstained cells), unless a5 shows predictable null.
(b) E14 (N110 composition, rebuilt via n110_score.py / n085_score.py helpers; must reproduce GOAL .70325) per target x direction:
    pooled r; within-slide r (slide-centred y and p; differs from pooled only for draw-1 grp:*); per-slide affine oracle
    (p calibrated per slide on the eval cells themselves); within-FOV r (FOV-centred); FOV-mean share of Var(Y) and of the residual.
(c) Implied max GOAL = mean over the 11 common targets x 2 directions of min(1, r_max) (primary = a4 main). Also E14 r / r_max
    (share of reliable signal captured). Kill/read: implied max < .80 -> .80 unreachable on the current labels (state it);
    >= .80 -> label noise alone does not forbid .80 (headroom = model). No GOAL claim; effect n/a (measurement).
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N126 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N126 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N126-slug/ + external absolute paths -->

## Next
