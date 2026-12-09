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

STAGE 1 code (2026-12-09, before any N128 job; results/N128-.../):
- BSCCM_pack_sbiad452_cc.py = verbatim copy of scripts/pack_sbiad452.py (+3-line header). DEVIATION (source file only): the brief named
  results/N081-.../codex_fix/pack_sbiad452.py, but that copy predates the 2026-11-24 donor-2 zarr metadata recovery and the image-derived
  labels (N080/N081 Evidence) and cannot pack sample2; the pre-registration requires "labels image-derived as in N080" = scripts/ version.
- BSCCM_train_ifc_decomp_cc.py = copy of scripts/train_ifc_sandbox.py (the integrated N080 trainer: Codex build + Claude fold statistics,
  the version that produced N080; the codex/ copy lacks the fold statistics) + N128 extensions: --train-samples/--test-samples
  (each training sample split 80/20 by a name-keyed fixed --split-seed 0 -> identical held-out cells in every run that trains on it),
  --decomp (DecomposedHead: shared w0 + per-source delta_s, zero init, loss += 1e-2 * sum of squares of all delta weights+biases;
  per-source FiLM h = f*(1+gamma_s)+beta_s on the pooled 2048-d ResNet-50 feature, zero init; sources = training samples; seen
  in-session cells use their source's FiLM+delta, unseen samples use w0 on f*(1+mean gamma)+mean beta). Recipe unchanged otherwise:
  'full' regime, ResNet-50 from scratch, 15 epochs, bs 256, AdamW lr 5e-4 wd .05 OneCycle, D4+shift aug, bf16. Fold statistics as N080:
  marker cofactor + chan_scale from the training cells; per-run z of training runs from their 80 % training cells, test runs from their
  own truth (metrics only; Pearson r per run is invariant to it).
- BSCCM_test_decomp_head_cc.py: 5/5 PASS (BSCCM_test_decomp_head_cc.log): shapes, zero init = shared head, unseen = w0 + mean FiLM exactly
  and invariant to (and no gradient into) every delta head, seen routing, L2 value, CPU CLI smoke both arms + name-keyed split identity.
IMPLEMENTATION CHOICES not fixed by the pre-registration (fixed now, before any result):
- Model selection: FINAL epoch (the 80/20 design has no validation donor; selecting on the in-session held-out would bias estimand (i));
  N080 selected the best epoch on a separate validation donor. Held-out loss is logged only. kNN baseline off (--knn-impute 0).
- 1a r(iii) per marker = mean over the other-donor samples of the per-sample r (each sample scored separately, like (i) and (ii));
  r(ii) = the other session of the same donor (train sample1_early -> sample1_late; train sample2_early -> sample2_late).
- 1b unseen-donor score = macro r on sample2_early + sample2_late pooled (each run z-scored on its own truth, as N080 pooled the test
  donor); per-run values reported. Seed spread for the gate = max over the two arms of |macro r seed 0 - seed 1|; the range of the paired
  per-seed difference is reported next to it.
- GOAL-style summary (min / mean / count r >= .8 over the 9 IFC markers) reported for 1b as a side number.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N128 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N128 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N128-slug/ + external absolute paths -->

## Next
