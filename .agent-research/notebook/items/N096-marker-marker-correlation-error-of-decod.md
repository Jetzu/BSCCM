# N096 · Marker-marker correlation error of decoded predictions (BSCCM co-measured pairs + ImageStream 36 pairs) and a correlation-matching decoder loss

type: exp · date: 2026-11-27 · status: done
goal_effect: worse · scale: module · value: void

## Goal
User 11-27: "On the decoding of the markers can we please look at the correlation error between the different markers try this out".
(1) Measure how wrong the predicted marker-marker correlations are; (2) try decoders/losses that fix them; (3) see what that costs
or gives on GOAL. Run under STALL_OVERRIDE (user request) in parallel with review N095.

## Plan
PRE-REGISTERED 2026-11-27 before any N096 result.
Co-measured pairs. BSCCM: only the pooled-panel targets are measured on the same cell (grp:CD3/CD19/CD56, grp:CD45, grp:CD16 on
both draws, + grp:CD123/HLA-DR/CD14 on draw 0) and each single:X with the autofl background target (8 pairs). Single markers are
never co-measured with each other in BSCCM. ImageStream sandbox (S-BIAD452): all 9 markers per cell -> 36 pairs.
Correlation error of a pair = r(pred_a, pred_b) - r(label_a, label_b) on the test cells where both are measured; summary =
mean |error| over pairs (BSCCM: per direction, then mean of b10/b01; sandbox: the registered N080/N087 36-pair mean_abs_bias).
A. Measurement (descriptive, no bar): N085 record E8, its members and the n051 single model on BSCCM, overall and within the
   gated cell types (draw-0 pooled cells only: cls3). Expectation: predictions over-state between-type correlations (|r_pred| >
   |r_true|) because all outputs are driven by the same cell-type features.
B. BSCCM frozen n051_v10_base features (2048-d, both directions): linear decoder trained with MSE (control) vs MSE + lambda x
   squared error between the batch correlation of predictions and the SOURCE-draw label correlation over co-measured pairs
   (lambda grid 1, 10, 100); plus a training-free post-hoc recolouring of the control (whiten predicted, recolour to the
   source-draw label correlation; pooled block ZCA, single:X anchored on autofl). lambda for the primary arm = the largest
   lambda whose inner source-draw validation mean r is within .005 of lambda=0. PRIMARY B: correlation error of the selected
   arm vs control on the held-out draw; "fixed" = error reduced by >= 50 % with GOAL(common-11) drop <= .005. Secondary: per-target
   r, the recolouring arm, the lambda curve.
C. Sandbox, same recipe as N080 single/full (15 ep, resnet50): single + corr loss to the validation donor's joint label
   correlation (same external joint data as the N087 marker prior), lambda 1, 10, 100; full + corr loss to the training donor's
   correlation, lambda 10. 3 held-out donors each (12 runs, ~1.5 H100-h). PRIMARY C: 36-pair error of the best-on-validation
   single+corr arm vs N080 single (.229 mean; full .189): success = mean <= .21 AND lower than single on 3/3 donors (same bar as
   the N087 marker prior). Secondary: macro r (loss > .02 = cost), within-type pairs (CD4-CD8 in T cells, N080 key pairs).
AMENDMENT 2026-11-27 (after the Codex red-team codex_rt/redteam.md, BEFORE any sandbox run started and before reading the full B
results): (C) checkpoint selection uses the N080 validation loss WITHOUT the correlation term (validation_loss corr=False), so arms
and control share the selection rule; PRIMARY C = lambda 10 fixed (no per-fold selection; 1 and 100 descriptive); the treated single
arm additionally sees the validation donor's joint label correlation (by design, as the N087 prior). (B) the headline is split by
pair kind: pooled-marker pairs shared by fit and test (primary), pairs with no fit labels (grp:CD123/HLA-DR/CD14 in b10) and
single~autofl pairs (autofl is not a GOAL target) reported separately; every summary asserts the expected finite pair count;
the 'floor' is renamed 'source-transfer reference' (not a bound); lambda eligibility is reported per direction and a direction
with no eligible lambda reports "no eligible lambda" (no primary effect from it).
Kill: B and C both miss their bars -> correlation matching on the predicted means does not fix co-expression; record and stop.
GOAL effect: B is a frozen-feature probe (not a GOAL record attempt); an improvement claim would need a pre-registered E8
ensemble re-score > .7021 as a follow-up.

## Changes
n096_bsccm.py (A+B), n096_train_ifc_sandbox.py (--corr-match/--corr-source; checkpoint selection on the N080 loss only after red-team #3), n096_sandbox.sbatch.

## Evidence
Jobs: 1471668 (B, CPU), 1471889 (C sandbox, 12 runs, /hnvme/workspace/v181bb10-bsccm/runs/n096/sb_*; 1471630 cancelled while
pending for the red-team fix). Codex red-team codex_rt/redteam.md (7 findings; #1 #3 #4 #5 #6 reproduced by reading the code/mask counts
and handled by the pre-results amendment; #7 = validation rows come from the encoder's own training rows, noted as a limitation).
A (record E8, descriptive, a_corr_errors.csv): predictions over-state pooled-pair correlations (b10 grp:CD3/CD19/CD56 ~ grp:CD45
true .667 vs pred .961); single:X ~ autofl label correlations flip sign between draws (CD3 -.31/+.34, HLA-DR .37/-.21).
B (frozen n051 features; b_summary.csv, b_err_by_pairkind.csv), |error| on SHARED pooled pairs (b01 / b10), GOAL of the probe:
  control .162/.165, GOAL .6647 | corr 1 .117/.154, .6414 | corr 10 .128/.137, .6244 | corr 100 .108/.123, .5969 |
  recolour .140/.143, .6286 | source-transfer reference .113/.111. Inner-validation r drop vs lambda 0: >= .017 for every lambda
  (b10 .7871 -> .7704, b01 .7483 -> .7291) -> NO ELIGIBLE LAMBDA in either direction; max error reduction 33 % (< 50 % bar).
C (sandbox 36-pair registered error, donors 0/1/2, mean; macro r mean): one-marker control .271/.210/.207 = .229 (r .519);
  all-marker .198/.200/.169 = .189 (r .588); one-marker + corr 1 .220 (r .538); + corr 10 (PRIMARY) .192/.272/.179 = .214, 2/3
  donors below control (r .535); + corr 100 .157/.206/.149 = .171, 3/3 below control and below all-marker (r .506, -.013);
  all-marker + corr 10 .326/.186/.234 = .249 (r .469, worse than all-marker on both).
Plot: .agent-research/plots/coexpression-error-36pairs_2026-11-29_0839.png

## Outcome
B FAIL (no eligible lambda; GOAL of the probe -.023 at lambda 1). C PRIMARY FAIL (.214 > .21, 2/3 donors). Matching the predicted
MEANS to a fixed correlation target trades per-cell accuracy for co-expression on BSCCM, because the label correlations themselves
shift between draws (source-transfer reference error .11 is about what any inductive matching can reach). Descriptive, NOT
confirmed: sandbox one-marker + corr 100 reaches .171 (3/3 donors, below all-marker .189) at macro r -.013 -> worth one
pre-registered replication (new seed) if co-expression fidelity becomes a goal. Matching the training donor's correlation in the
all-marker regime hurts (donor shift). GOAL effect: worse (frozen-feature probe), --void (not the record protocol).

## Outputs
a_corr_errors.csv, a_goal.csv, b_*.csv, b_err_by_pairkind.csv, sandbox_eval/, plot_coexpr.csv, codex_rt/; runs /hnvme/workspace/v181bb10-bsccm/runs/n096/.

## Next
