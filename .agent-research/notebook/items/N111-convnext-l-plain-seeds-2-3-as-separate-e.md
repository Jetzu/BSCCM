# N111 · ConvNeXt-L plain seeds 2+3 as separate ensemble members (motivated by a post hoc look at N110 E12; pre-registered before the runs)

type: exp · date: 2026-12-08 · status: done
goal_effect: flat · scale: knob · value: 0.7017

## Goal
Test whether more ConvNeXt-L plain seeds, entered as separate equal-weight members, lift the ensemble past the record bar.

## Plan
PRE-REGISTERED 2026-12-08 09:36:56 CET before any N111 job. DISCLOSURE: the design (plain L seeds as separate members) was chosen after a post hoc look
at the test draws (N110 results/posthoc_member_contrib.csv: E12 .70084; the same 12 members with the two L plain seeds entered
separately .70144). That look is selection on test; only the two NEW seeds (s2, s3) are untouched evidence.
Runs: 4 fine-tunes = the N110 L plain recipe (n110_ft.sbatch; SRC n085_cnxs120_plain_s0_b10 / n083_cnxs120_s0_b01; arch convnext_large;
the N110 L encoders) with seed 2 and seed 3, both directions -> n111_cnxl_plain_s{2,3}_{b10,b01}.
PRIMARY: GOAL(E10 + cnxl_comp + cnxl_plain_s0 + s1 + s2 + s3 as 4 separate members, 15 members) > .7021.
Kill: PRIMARY <= GOAL(E12) computed exactly (the N110 L members as pre-registered there).
Secondary: same set with the 4 L plain seeds as ONE member (seed mean); if N110 B400 completes, the PRIMARY set + cnxb4_plain +
cnxb4_comp; single L plain per seed and 4-seed mean; paired field-bootstrap CIs vs E10 and vs E12. GPU: 4 x ~35 min (1 GPU each).

## Changes

## Evidence
Jobs 1579979-1579982 (n111_ft.sbatch, 1 GPU each, 15-50 min, all COMPLETED 0:0): n111_cnxl_plain_s{2,3}_{b10,b01}.
n111_score.py -> n111_scores.csv (all provenance checks passed):
  E10 .69931; E12 .70084; PRIMARY (E10 + L comp + L plain s0-s3 as 4 separate members, 15) .70227 (b10 .71115 / b01 .69339):
  vs E12 +.00143 [+.00003, +.00315], vs E10 +.00296 [+.00056, +.00564] (paired field bootstrap); 4-seed mean as ONE member .70093.
  -> pre-registered rule: PRIMARY > .7021 (IMPROVED), by .0002.
  single L plain per seed: .6768 / .6835 / .6788 / .6828 (b01: .6656 / .6686 / .6712 / .6802).
Skeptic controls (post hoc, saved predictions, CPU):
  - 4 separate seed members == the L plain 4-seed mean at weight 4/15 (vs 1/12 as one member): the effect is a RE-WEIGHTING toward
    the strongest single family. skeptic_weight_curve.csv: GOAL vs that weight w is smooth with a plateau .7020-.7023 for w .20-.40
    (peak .70232 at .30; 4/15 = .27 is on the plateau, not a spike); both directions rise until w ~.25 (b10) / ~.35 (b01).
  - skeptic_leave_one_seed_out.csv: dropping one seed gives .70232 / .70180 / .70212 / .70177 -> 2 of 4 below .7021: the bar crossing
    is fragile.
  - untouched evidence only (seeds s2, s3 as separate members, without s0/s1): .70168 (< .7021).
  - same principle on the B family (2 seeds separate): +.0002 in E10, +.0004 in E12 (skeptic_family_weighting.csv).
  Confirmation with fresh seeds pre-registered and running as N112.

## Outcome
Pre-registered rule met (.70227 > .7021 by .0002) but NOT CONFIRMED by the pre-registered fresh-seed replication N112 (.70134, FLAT).
Recorded as FLAT and NOT counted as a record (Claude decision 2026-12-08): the design was test-informed (disclosed in Plan), the
crossing was fragile (leave-one-seed-out 2/4 below the bar; untouched s2/s3 alone .70168), and untouched seeds s4-s7 do not reproduce it.
The underlying effect (L plain family weight ~.25-.30) is real but ~+.0005-.0014 over E12 (plots/goal-n111-sets_2026-12-08_1200.png,
plots/goal-vs-lplain-weight_2026-12-08_1201.png).
Label value: effect.sh refuses `flat` at the raw .70227 (it clears the bar) and asks for replication; the replication (N112) failed, so the
recorded value is the N111 design (L plain seeds as separate members) on ALL 8 available seeds, .70169 (N112 n112_scores.csv,
'all 8 L plain seeds separate'), not the single favourable 4-seed draw. Raw pre-registered value kept above for transparency.

## Outputs
results/N111-convnext-l-plain-seeds-2-3-as-separate-e/: n111_ft.sbatch, jobs.txt, n111_score.py, n111_scores.csv,
skeptic_weight_curve.csv, skeptic_leave_one_seed_out.csv, skeptic_family_weighting.csv, plot_goal_sets.csv.

## Next
See N112 (confirmation failed).
