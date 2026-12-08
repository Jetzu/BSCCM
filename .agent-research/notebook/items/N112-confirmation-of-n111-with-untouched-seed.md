# N112 · Confirmation of N111 with untouched seeds: E10 + L comp + 4 fresh ConvNeXt-L plain seeds (s4-s7) as separate members vs .7021

type: exp · date: 2026-12-08 · status: done
goal_effect: flat · scale: knob · value: 0.7013

## Goal
Confirm N111 on evidence untouched by its test-informed design: the same structure with only NEW ConvNeXt-L plain seeds.

## Plan
PRE-REGISTERED 2026-12-08 10:33:25 CET before any N112 job. Why: N111 crossed .7021 by .0002 with a member structure (L plain seeds as separate members =
L plain family at weight 4/15) chosen after a post hoc look at the test draws; leave-one-seed-out gives .7018-.7023 and the untouched
seeds s2/s3 alone .7017. This confirmation uses no N110/N111 L plain seed.
Runs: 8 fine-tunes = the N111 recipe (n111_ft.sbatch logic; SRC n085_cnxs120_plain_s0_b10 / n083_cnxs120_s0_b01; arch convnext_large;
N110 L encoders) with seeds 4, 5, 6, 7, both directions -> n112_cnxl_plain_s{4..7}_{b10,b01}.
PRIMARY: GOAL(E10 + cnxl_comp + cnxl_plain_s4, s5, s6, s7 as 4 separate members; 15 members) > .7021.
Kill: PRIMARY <= GOAL(E12) (.70084, N110 interim set). Secondary: all 8 L plain seeds (s0-s7) as separate members (19 members);
weight curve of the fresh 4-seed mean; per-direction; paired field-bootstrap CIs vs E10/E12. If PRIMARY fails, N111's crossing is
reported as not confirmed. GPU: 8 x ~35 min, 1 GPU each (~5 GPU-h).

## Changes

## Evidence
Jobs 1580544-1580550 + 1581047 (resubmit of 1580543 after NODE_FAIL, fresh start; n112_ft.sbatch, 1 GPU each, all COMPLETED 0:0):
n112_cnxl_plain_s{4..7}_{b10,b01}. n112_score.py -> n112_scores.csv (all provenance checks passed; field bootstrap 2000/direction):
  E10 .69931; E12 .70084; PRIMARY (E10 + L comp + fresh L plain s4-s7 as 4 separate members, 15) .70134 (b10 .70968 / b01 .69299):
  vs E12 +.00050 [-.00107, +.00256], vs E10 +.00203 [-.00027, +.00497]. -> pre-registered rule: FLAT (E12 < .70134 <= .7021).
  Secondary: all 8 L plain seeds separate (19 members) .70169 (vs E12 +.00085 [-.00149, +.00394]); fresh 4-seed mean as ONE member
  .70064; N111 set (s0-s3 separate) re-scored here .70227 (identical to N111).
  Single L plain per seed: s4 .6745, s5 .6807, s6 .6769, s7 .6737; fresh mean .6764 (sd .0032) vs s0-s3 .6805 (sd .0032), Welch ns
  (plots/goal-single-cnxl-seeds_2026-12-08_1201.png): the fresh seeds are ~.004 weaker singles, within 1.5 x seed sd.
  Weight curve of the fresh 4-seed mean (n112_weight_curve_fresh.csv): peak .70135 at w .25 vs the s0-s3 curve's .70232 at w .30;
  both curves rise from .69973 (w 0) and fall past w ~.3; the fresh curve sits ~.001 lower everywhere
  (plots/goal-vs-lplain-weight_2026-12-08_1201.png).
## Outcome
FLAT (.70134; bar .7021). N111's bar crossing is NOT confirmed: with untouched seeds the same structure gives E12 +.0005 (CI spans 0).
Up-weighting the ConvNeXt-L plain family (w ~.25-.30) is a real but small effect (+.0005 to +.0014 over E12, +.002 to +.003 over E10),
below the 2 x noise bar; N111's .70227 was a favourable seed draw on top of a test-informed design.

## Outputs
results/N112-confirmation-of-n111-with-untouched-seed/: n112_ft.sbatch, jobs.txt, n112_score.py, n112_scores.csv,
n112_weight_curve_fresh.csv, plot_single_seeds.csv, plot_weight_curve.csv. Predictions: /hnvme/workspace/v181bb10-bsccm/runs/n112_cnxl_plain_s*/.

## Next
Stop adding seeds/weights to the L family (expected gain < noise). Remaining open lever in this lineage: N110 B400 (E14).
