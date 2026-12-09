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

STAGE 2 DETAILS (fixed 2026-12-09 09:51 CET, after the stage-1 gate PASSED (+.0191, 2 seeds) and before any stage-2 code/job):
Trainer: scripts/train_lf.py --ext-ifc (N081 two-stem: BSCCM LED stem + S-BIAD452 BF1/BF2/SSC stem, shared trunk, shared marker heads with
per-dataset affine), extended to --arch convnext_large (currently resnet50 only) and given a source-decomposed head (--decomp-sources): shared
head w0 + per-source delta heads (L2 1e-2) + per-source FiLM on the pooled feature, exactly the stage-1 module (BSCCM_train_ifc_decomp_cc.py),
sources = each SOURCE-draw BSCCM slide (slide id) + each S-BIAD452 sample (5); test-draw cells predicted with w0 + mean FiLM over BSCCM
sources. Overlap markers supervised from S-BIAD452: CD14, CD19, CD3, CD45, CD56 (others masked); --ext-w .5 (N081 default), all 5 IFC samples
used for training (no IFC test donor needed). Recipe = n110_cnxl_plain_s0_<d> (L SSL encoder of the direction, seed 0, 10 epochs) with w_cls 0
(N130) for b01. Runs: n128_s2_cnxl_decomp_s0_{b10,b01}; controls (existing): n110_cnxl_plain_s0_b10, n130_n110_cnxl_plain_s0_wcls0_b01.
Secondary arm (same job): POOLED two-stem (--ext-ifc without --decomp-sources), n128_s2_cnxl_pooled_s0_{b10,b01} -> isolates decomposition.
PRIMARY (as pre-registered): GOAL(E14 + decomposed member) > .7087. Reported (GOAL re-based after pre-registration): per-marker r / min8 / mean8
of the decomposed single vs control and vs pooled; E14-wcls0 + member. Kill: decomposed single mean8 <= control mean8.
Compute: 4 runs x ~1 GPU-h.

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

JOBS (2026-12-09): pack CPU job 15984648 (7.7 min, exit 0; 274,050 cells: sample0 78,609, sample1_early 73,317, sample1_late
69,114, sample2_early 31,280, sample2_late 21,730; /p/scratch/hai_1421/bsccm/external/sbiad452_pack, logs/BSCCM_N128_pack_15984648.out);
GPU 15984649 = 1b (4 runs, 8.3 min, exit 0; BSCCM_jobs_1b_cc.txt), GPU 15984650 = 1a (2 runs, 4.5 min, exit 0; BSCCM_jobs_1a_cc.txt);
outputs /p/scratch/hai_1421/bsccm/runs/n128_{1a_s1e,1a_s2e}_seed0, n128_1b_{pooled,decomposed}_seed{0,1} (r_per_marker.csv,
metrics.json, eval_preds.npz, result.json); logs/BSCCM_N128_1{a,b}_*.out. Scoring: BSCCM_score_stage1_cc.py.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
STAGE 1 (seed 0 for 1a; seeds 0,1 for 1b; final-epoch models, ResNet-50, 15 epochs, 'full' regime).
1a SHIFT LADDER (macro r over 9 markers; .agent-research/results/N128-source-decomposed-multi-source-training/BSCCM_n128_1a_ladder_summary.csv, per marker BSCCM_n128_1a_ladder_per_marker.csv):
| train | (i) in-session 20 % | (ii) same donor other session | (iii) other donors (mean of per-sample r) | drop_session | drop_donor |
| sample1_early (58.7k train cells) | .917 | .586 (sample1_late) | .540 (sample0 .663, sample2_early .566, sample2_late .391) | .331 | .377 |
| sample2_early (25.0k train cells) | .859 | .693 (sample2_late) | .451 (sample0 .355, sample1_early .540, sample1_late .458) | .166 | .408 |
drop_donor - drop_session = +.046 (train sample1_early) / +.242 (train sample2_early). Caveat: for train sample1_early one other-donor
sample (sample0 .663) scores ABOVE the same donor's other session (.586); per-sample r in r_per_marker.csv of each run.
1b UNSEEN DONOR sample2_early+sample2_late pooled (train sample0 + sample1_early; .agent-research/results/N128-source-decomposed-multi-source-training/BSCCM_n128_1b_gate.csv, per marker/per run
BSCCM_n128_1b_per_marker.csv):
| arm | seed 0 | seed 1 | mean |
| POOLED | .5557 | .5491 | .5524 |
| DECOMPOSED (w0 + mean FiLM) | .5753 | .5677 | .5715 |
| DECOMPOSED - POOLED | +.0196 | +.0186 | +.0191 |
Seed spread (max over arms of |seed0 - seed1|) .0076; paired-difference range .0010.
Per run: sample2_early POOLED .609/.596 vs DECOMPOSED .641/.629 (+.032/+.034); sample2_late POOLED .491/.494 vs DECOMPOSED .488/.482
(-.003/-.012) -> the gain sits entirely in the early session of the unseen donor. Per marker (test:all, mean of 2 seeds): CD19 .153 ->
.320, CD4 .222 -> .351, CD3 .588 -> .666 up; CD56 .428 -> .346, CD8 .431 -> .337, Siglec8 .696 -> .656 down; CD15/CD14/CD45 ~flat.
GOAL-style side numbers (9 IFC markers, test:all): min r POOLED .153/.153, DECOMPOSED .326/.292; count r >= .8: 2 (CD15, CD45) in all four runs.
In-session held-out (seen sources): POOLED .8997/.8996, DECOMPOSED .8998/.8994 (no cost in-distribution).

## Outcome
STAGE 1 VERDICT (item stays open; stage-2 decision with the main agent):
PRIMARY gate: DECOMPOSED - POOLED = +.0191 (mean of 2 seeds) > +.01 AND > seed spread .0076 -> PASS (.agent-research/results/N128-source-decomposed-multi-source-training/BSCCM_n128_1b_gate.csv).
Caveats for the stage-2 decision: n = 1 unseen donor and 2 seeds; the gain is carried by sample2_early only (sample2_late -.003/-.012),
and is a per-marker trade (CD19/CD4/CD3 up, CD56/CD8/Siglec8 down).
1a reading (pre-registered falsifier (b)): drop_donor > drop_session + .01 for both training samples (+.046, +.242) -> donor shift is
LARGER than session shift -> falsifier (b) NOT triggered; more donors remain a candidate lever. Weak for train sample1_early (+.046;
sample0 beats sample1_late), strong for sample2_early (+.242, smaller training set).
<!-- on close: bin/effect.sh N128 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N128 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N128-slug/ + external absolute paths -->
.agent-research/results/N128-source-decomposed-multi-source-training/: BSCCM_pack_sbiad452_cc.py, BSCCM_train_ifc_decomp_cc.py, BSCCM_test_decomp_head_cc.py(+.log), BSCCM_score_stage1_cc.py,
BSCCM_jobs_1a_cc.txt, BSCCM_jobs_1b_cc.txt, BSCCM_n128_1a_ladder_summary.csv, BSCCM_n128_1a_ladder_per_marker.csv, BSCCM_n128_1b_per_marker.csv,
BSCCM_n128_1b_gate.csv. External: /p/scratch/hai_1421/bsccm/external/sbiad452_pack (lf.npy 27 GB, labels.npz, pack.json),
/p/scratch/hai_1421/bsccm/runs/n128_*.

## Next
