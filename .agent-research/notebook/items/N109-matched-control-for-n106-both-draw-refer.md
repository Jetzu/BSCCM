# N109 · Equal-budget control for N106: both-draw training mixture with cells, steps and SSL init matched to the inductive b01 model (does not isolate draw-1 labels: images and label counts change with the mixture)

type: analysis · date: 2026-12-04 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal
Gate b430310db0b03b1e (XF1/XF2/AF1): N106's +.032 confounds draw-1 labels with 2.5x data volume and SSL-init exposure to the draw-1 test images.

## Plan
PRE-REGISTERED 2026-12-04 before the runs. Measurement only (sees draw-1 training-split labels by design; never a member).
Arm M: n051_v10_base b01 recipe with --protocol fov (split-0 fields of both draws) --max-train 127946 (random subset, seeded) so cells and
steps equal the inductive b01 model, SSL init n031_ssl_aug_ex1 (draw-0 images only, = the inductive b01 init), seeds 0 and 1.
Comparison on the b01 GOAL cells: M vs the inductive n051_v10_base b01 (seed 0 .6592) and n051_v10_base_s1 b01 (.6613), 2-seed means.
Readout: delta_M = M - inductive at equal volume/steps/init = effect of including draw-1 labels; N106's +.032 (vs E8) / reference-vs-
inductive-single gap is the upper bound. delta_M >= +.02 -> draw-specific labels carry most of the gap; <= +.005 -> the N106 gain was
mostly volume/exposure.

## Changes

## Evidence
Jobs 1546165 (s0) / 1546166 (s1), train.sbatch (OVR protocol=fov max_train=127946 init_ssl=n031_ssl_aug_ex1), 1 GPU each, ~20 min.
Leak check: the 26,322 b01 GOAL cells are a subset of M's 39,435 held-out eval cells; train 127,946 cells (= inductive b01).
n109_score.py -> n109_scores.csv, n109_boot.csv (1000 paired resamples of test fields). GOAL on the b01 GOAL cells:
inductive n051 .6592 / .6613 (mean .6603); matched M .6745 / .6753 (mean .6749); N106 reference .7112 / .7183 (mean .7147); E8 .6869.
delta_M = +.0147 (field-bootstrap SD .0093, 95% [-.0023, +.0346]); delta_R (N106 ref - inductive, single models) = +.0545 (SD .0073).
Ratio delta_M / delta_R = .27 (descriptive only, not a label share; see Outcome).
Plot: plots/goal-b01-n109_2026-12-04_1429.png (2 seeds per arm; paired t-tests by seed index, Holm p .059, ns).

## Outcome
Pre-registered readout: INTERMEDIATE (+.005 < delta_M = +.0147 < +.02); the field-bootstrap CI includes 0.
Corrected after gate 6547a227 XF2 (reproduced first-hand): M is an equal-budget comparison of two supervised training MIXTURES, not a
label isolation. Its 127,946 cells are 41,080 draw-0 + 86,866 draw-1 cells (random subset of split-0 fields of both draws; the
inductive model uses all splits of draw 0); per-marker label counts change (CD19 12,768 -> 6,705, HLA-DR 20,881 -> 17,338,
CD3 6,538 -> 12,185, CD16 9,397 -> 11,765). The pre-registered thresholds and the 'upper bound' reading are withdrawn.
Per marker (n109_per_target.csv, 2-seed means): M recovers most of the unmatched reference's gain on the known b01-deficit markers,
HLA-DR +.123 (ref +.138) and grp:CD45 +.053 (ref +.062), plus CD56 +.031, CD3 +.026, grp:CD3/CD19/CD56 +.031, with FEWER HLA-DR labels;
single:CD123 collapses -.127 in both seeds (.349/.358 vs .460/.501) although its label count only drops 18.2k -> 15.9k; CD19 -.016.
Post hoc, descriptive only (not pre-registered; CD123 is the largest adverse target and stays in the GOAL): mean without CD123 inductive
.678, M .707, reference .725.
Reading: draw-1 training cells (images + labels together) fix most of the HLA-DR / grp:CD45 deficit at equal budget; this N109 cannot
say whether the labels or the images do it. A label-specific test needs a fixed image pool with label access varied.
Measurement only (sees draw-1 labels), never a GOAL member.
si: yes

## Outputs
results/N109-*/: train.sbatch, jobs.txt, n109_score.py, n109_scores.csv, n109_boot.csv, plot_goal_b01.csv.
Runs: /hnvme/workspace/v181bb10-bsccm/runs/n109_matched_fov_s{0,1}/ (ckpt.pt, eval_preds.npz, result.json).

## Next
If needed: separate volume from SSL exposure (N106 recipe with the draw-0-only init). Inductive levers it points to: encoder
quality/SSL scale on draw-0 images (N103 ConvNeXt-B running) rather than draw-matching tricks.
