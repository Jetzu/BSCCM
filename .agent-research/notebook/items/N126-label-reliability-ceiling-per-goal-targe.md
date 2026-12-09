# N126 · Label-reliability ceiling per GOAL target: null-label variance on unstained slides through the v10 extraction + per-slide error decomposition (is .80 reachable on this metric?)

type: analysis · date: 2026-12-09 · status: open
goal_effect: n/a · scale: ? · value: - · why: measurement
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
New code only (no label or model change): results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_reliability_ceiling_cc.py (a), BSCCM_e14_slide_decomp_cc.py (b, a5, c),
BSCCM_per_marker_ceiling_cc.py (per-single-marker view, added after the coordinator relayed the user's GOAL re-base to
min over the 8 single markers >= .80; same numbers, no new computation). Login node CPU, < 1 min each.

## Evidence
Commands: `source env.sh; python3 -I results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_reliability_ceiling_cc.py; python3 -I .../BSCCM_e14_slide_decomp_cc.py;
python3 -I .../BSCCM_per_marker_ceiling_cc.py` (2026-12-09).
- VALIDATION PASS (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_validation_cc.csv): re-implemented raw unmixing vs the authors' unmixed values r >= .9989 (CD19 draw 0;
  all others 1.0000); reconstructed label vs v10 Y on the GOAL eval cells r >= .9968 (CD19 draw 0), all other 21 target x draw 1.0000;
  curation replay error 0.0. Gate (r >= .9) passed -> no 'approximate' flag on the extraction (the null itself remains an assumption, see Caveats).
- E14 rebuilt from the N110 helpers reproduces GOAL .70325 (b10 .71288, b01 .69363; assert in BSCCM_e14_slide_decomp_cc.py).
- (a) null reliability (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_reliability_cc.csv; n_null 16,338 draw 0 / 46,729 draw 1). Per-SINGLE-marker ceiling, mean of
  b10/b01 (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_per_marker_ceiling_cc.csv); primary = null detrended like the labels; conservative = null without detrend
  / asinh delta-method:
  | marker | E14 r (b10/b01, mean) | r_max b10/b01 | r_max mean primary | conservative (nodetrend / delta) | E14 within-FOV | .80 reachable? |
  | CD19   | .380/.371 .376 | .873/.625 | .749 | .421 / .420 | .561 | NO (both estimates < .80) |
  | CD56   | .498/.588 .543 | .727/.799 | .763 | .238 / .125 | .633 | NO (both < .80) |
  | HLA-DR | .525/.456 .491 | .999/.924 | .962 | .907 / .903 | .508 | not forbidden by additive label noise |
  | CD14   | .852/.835 .844 | .997/.935 | .966 | .934 / .908 | .868 | already above |
  | CD123  | .636/.635 .635 | .987/.974 | .980 | .964 / .963 | .667 | not forbidden |
  | CD3    | .823/.773 .798 | .982/.985 | .984 | .959 / .946 | .813 | not forbidden |
  | CD45   | .733/.832 .782 | 1.000/.997 | .999 | .996 / .996 | .775 | not forbidden |
  | CD16   | .914/.895 .904 | 1.000/1.000 | 1.000 | 1.000 / 1.000 | .910 | already above |
  Pooled targets r_max b10/b01: grp:CD3/CD19/CD56 .920/.911, grp:CD45 .960/.717, grp:CD16 .989/.967 (nodetrend .808/.678, .900/.443,
  .966/.905). Null variance is FOV-structured (between-FOV share of the detrended null .48-.94; trend removed .21-.89 of null var).
  Draw-1 unstained replicates agree (CD19 rep0 .815 vs rep1 .690; others within .04).
- (a5) null predictability (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_null_predictability_cc.csv): r(E14 head, null label) on unstained eval cells |r| <= .13 for all
  targets except CD56 (.316 b10 / .254 b01) and grp:CD3/CD19/CD56 b10 (.146) -> the CD56 'null' partly carries image-predictable
  signal (residual autofluorescence/crosstalk unmixed into CD56), so the CD56 ceiling is partly underestimated.
- (b) E14 decomposition (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_e14_decomp_cc.csv): single markers have one slide per draw, so pooled = within-slide = slide-affine
  oracle. Only draw-1 grp:* have 2 slides: within-slide vs pooled .811 vs .796 (grp:CD3/19/56), .663 vs .664 (grp:CD45), .801 vs .786
  (grp:CD16); per-slide affine oracle +.002-.035; grp:CD45 per replicate rep0 .582 vs rep1 .884. GOAL-level: within-slide .7046,
  slide-affine oracle .7061, within-FOV .7437 (vs .70325). FOV-mean share of Var(Y) is largest for CD19 (.61/.47) and CD56 (.42/.36);
  of the E14 residual CD19 .69/.57, CD56 .50/.47, while E14 predictions carry .14-.21 there.
- (c) implied max (results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_ceiling_summary_cc.json, BSCCM_ceiling_table_cc.csv): common-11 mean r_max primary .9213 (null split-2
  only .9231); conservative nodetrend .7972 / delta-method .7945. Per-single-marker min over 8: primary .749 (CD19), conservative .125 (CD56).

## Outcome
Measurement (n/a). Extraction validated (r >= .997 vs v10 Y). Under the user's re-based GOAL (min over 8 single markers >= .80),
.80 is NOT reachable on the current labels for CD19 (ceiling .749 primary, ~.42 conservative; draw 1 .625) and CD56 (.763 primary;
draw 0 .727), even for a perfect image model; the label-side noise there is FOV-level background (background_lowess) error,
consistent with K028/K041/K043 and the .24-.43 cross-extraction agreement (N125 label_agreement.md). HLA-DR (.962), CD123 (.980),
CD45, CD3 are NOT capped by additive label noise: their gaps (.49, .64, .78, .80) are model/biology-side (or label errors an unstained
null cannot see). For the old common-11 metric the implied max is .92 (primary) / ~.80 (conservative), so .80 was borderline at best.
Caveats: (1) r_max is an UPPER bound: unstained cells only see additive background/unmixing/autofluorescence-residual error, not
staining-amount, multiplicative or neighbour-spill error; (2) the primary null is detrended with a trend fitted on the null itself
(cleaner than the stained-slide trend fit), the no-detrend variant over-states noise (the unstained slide spans other positions) ->
true value between the two; (3) CD56 null is partly E14-predictable (r .25-.32), so its ceiling is partly underestimated;
(4) one unstained slide per draw-replicate; CD19 draw-1 replicates differ (.815/.690). Reaching .80 on CD19/CD56 needs a label change
(per-cell/local background, re-extraction) or a metric ruling by the user, not a better model.

## Outputs
- results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_reliability_ceiling_cc.py, BSCCM_e14_slide_decomp_cc.py, BSCCM_per_marker_ceiling_cc.py
- results/N126-label-reliability-ceiling-per-goal-targe/BSCCM_validation_cc.csv, BSCCM_reliability_cc.csv, BSCCM_e14_decomp_cc.csv, BSCCM_null_predictability_cc.csv,
  BSCCM_ceiling_table_cc.csv, BSCCM_ceiling_summary_cc.json, BSCCM_per_marker_ceiling_cc.csv
- /p/scratch/hai_1421/bsccm/derived_ref/n126_null_labels.npz (null labels per target|draw, keys '<target>|<draw>|G' / '|null')

## Next
User ruling needed: CD19 and CD56 cannot reach .80 on v10 labels (min-over-8 GOAL capped at ~.75 by CD19). Options: label re-extraction
with a background model validated against an external reference, or exclude/re-define CD19/CD56 in the metric. HLA-DR and CD123 are
the model-side levers (ceiling > .96, E14 .49/.64).
