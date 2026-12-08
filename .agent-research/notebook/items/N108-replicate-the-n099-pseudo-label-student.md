# N108 · Replicate the N099 pseudo-label student (ResNet-50 seed 1) and train a ConvNeXt-S student, both directions: verified best single model for release

type: exp · date: 2026-12-04 · status: done
goal_effect: flat · scale: knob · value: void

## Goal
N099: the E8-teacher student is the best single model (.6816 vs control .6730, 1 seed). Replicate before releasing it (HF Jetzu77/BSCCM).

## Plan
PRE-REGISTERED 2026-12-04. Same teacher files as N099 (runs/n099/teacher_<d>.npz), --pseudo w .3. Arms: (a) ResNet-50 student seed 1
(n051_v10_base recipe + seed 1); (b) ConvNeXt-S student seed 0 (N085 cnxs plain recipe: b10 n085_cnxs120_plain_s0, b01 n083_cnxs120_s0).
PRIMARY (replication): mean of the two ResNet-50 student seeds (N099 seed 0 + seed 1) > mean of the two matched controls
(n051_v10_base seed 0 .6730 and a seed-1 control: the archived n051 seed-1 run if it exists, else the seed-0 control) by >= .0054.
Secondary: ConvNeXt-S student single GOAL vs cnxs plain single. Not a GOAL-record attempt (students add nothing to E8, N099/N102).

## Changes

## Evidence
Jobs 1545956-1545959 (runs/n108_*). n108_scores.csv (GOAL; b10/b01): control r50 s0 .6730 (.6867/.6592), control r50 s1 .6683
(.6752/.6613); student r50 s0 (N099) .6816 (.6953/.6678), student r50 s1 .6793 (.6891/.6695); cnxs plain .6677 (.6788/.6566);
cnxs student .6807 (.6929/.6685). PRIMARY: students mean .6804 vs controls mean .6706 = +.0098 (bar +.0054) -> REPLICATED.
Released (weights-only, scripts/export_hf.py group 'students'): HF Jetzu77/BSCCM students_N099_N108/ (24 files). Plot: plots/goal-single-model-r50_2026-12-07_0801.png (GOAL = mean of both directions, replicates = training seeds 0/1;
student r50 .6816/.6793 vs control .6730/.6683, paired t by seed, Holm p .078, ns at n=2; the pre-registered criterion is the
+.0054 bar, not a test). The earlier plots (2026-12-04_1300/_1432) used the two directions as replicates: withdrawn (gate XF3).

## Outcome
Single-model recipe confirmed: dense E8-teacher pseudo-labels give +.010 (ResNet-50, 2 seeds) and +.013 (ConvNeXt-S) over the plain
recipe; best single model .6816 (ResNet-50 student s0). Not a GOAL-record attempt: flat --void for the GOAL; released to HF. As 9th members of E8 (ens_boot.py, paired field bootstrap,
n108_ensemble_boot.csv; gate 6547a227 XF5): N099 student -.00008 [-.00079, +.00060], r50 student s1 +.00008 [-.00077, +.00094],
ConvNeXt-S student +.00068 [-.00011, +.00162] -> none resolvable; GOAL .6974 at best, far below the .7021 record bar.
<!-- then (registered projects with paper/): paper.sh si-add N108  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N108-slug/ + external absolute paths -->

## Next
