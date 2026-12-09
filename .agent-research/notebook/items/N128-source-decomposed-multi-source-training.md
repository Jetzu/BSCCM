# N128 · Source-decomposed multi-source training: shared head + per-source delta + instrument adapter over BSCCM slides, S-BIAD452 donors and Cleanet; S-BIAD452 leave-one-donor-out falsifier first

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 09:01 CET before any N128 code or job (review N125 portfolio, paradigm; lit_neighbours idea A,
outsider idea 2; diagnosis falsifier (b); red-team F1-F3: on BSCCM donor, draw, slide and staining session are confounded).
STAGE 1 (S-BIAD452 only; ImageStream BF1/BF2/SSC -> 9 markers on every cell, 3 donors; samples sample0, sample1_early/late,
sample2_early/late; pack = N081 pack_sbiad452.py, labels image-derived as in N080; trainer = N080 train_ifc_sandbox.py 'full' regime,
ResNet-50, 15 epochs, extended with --train-samples / --test-samples and a source-decomposed head).
 1a SHIFT LADDER: train on 80 % of sample1_early cells (seed 0); test r per marker on (i) the 20 % held-out sample1_early cells
    (in-session), (ii) sample1_late (same donor, other session), (iii) sample0 and sample2_* (other donors). Same for train = sample2_early.
    Estimand: drop_session = r(i) - r(ii), drop_donor = r(i) - r(iii), mean over the 9 markers.
 1b DECOMPOSITION: train on {sample0, sample1_early} (2 sources), test on sample2_early + sample2_late (unseen donor):
    POOLED (one head) vs DECOMPOSED (shared head w0 + per-source head delta_s with L2 penalty 1e-2, per-source FiLM on the pooled feature;
    predict the unseen donor with w0 and the mean FiLM). Same epochs, seed 0 and 1.
PRIMARY (stage-1 gate for stage 2): DECOMPOSED - POOLED macro r on the unseen donor > +.01 averaged over 2 seeds AND larger than the
seed spread. Kill stage 2 (BSCCM application): gate fails. Report 1a regardless: if drop_donor <= drop_session + .01, donor shift is not
larger than session shift -> more donors are not the lever (diagnosis falsifier (b)); if drop_donor >> drop_session, the opposite.
STAGE 2 (only if the gate passes; pre-registered now, details fixed before launch): BSCCM b01/b10 ConvNeXt-L plain recipe with the
decomposed head over sources = BSCCM source-draw slides + S-BIAD452 donors (masked loss on overlapping markers CD14, CD19, CD3, CD45, CD56);
PRIMARY GOAL(E14 + decomposed member) > .7087.
Compute: stage 1 ~10 runs x ~10 min (N080 5-9 min) ~= 2-3 GPU-h; stage 2 ~30 GPU-h.

## Changes
NOTE 2026-12-09 (after this pre-registration): GOAL re-based by the user to min-over-8-markers r >= .80 from a shared LF latent (GOAL.md; E14 baseline .376 = CD19). The pre-registered PRIMARY above stays the verdict rule; the new metric (min/mean/count >= .8 per marker) is reported and used as the effect.sh value.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N128 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N128 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N128-slug/ + external absolute paths -->

## Next
