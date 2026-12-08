# N120 · Lineage-conditional source-OOF stacked readout: per gated lineage ridge of each target on all heads (N114 ho2 OOF), applied to E12

type: exp · date: 2026-12-08 · status: done
goal_effect: worse · scale: module · value: 0.68888

## Goal

## Plan
PRE-REGISTERED 2026-12-08 19:03:19 CET, before any N114/N120 stacker is applied to test predictions (no GPU; reads N114 OOF). DISCLOSURE: the idea comes
from the N119 side diagnostics, which READ test-draw labels descriptively (K051: within-lymph HLA-DR routing gap); forking-path risk ->
judged only against the absolute record bar .7021, design fixed here.
Source side (inductive): N114 ho2 OOF of n114_cnxl_plain_s0_ho2_<d> (held-out SOURCE split-2 cells). Gate = argmax of the OOF heads
(grp:CD3/CD19/CD56, grp:CD16, single:CD14) -> lymph/gran/mono. Per lineage c and GOAL target j with >= 100 labelled OOF cells: ridge of
the label on all K heads (standardised with the lineage's OOF statistics) + intercept, alpha from {1e-2,1e-1,1,10,100} x n by 5-fold
FOV-grouped CV (same code as N114); fewer than 100 cells -> the all-cell N114 stacker for that target.
Test side: gate = argmax of the E12 mean heads (label-free, as N116); apply the gated lineage's stacker to E12.
PRIMARY: GOAL(E12, lymph-gated cells stacked, other cells E12) > .7021. Kill: within-lymph HLA-DR r of the PRIMARY set <= E12's in both
directions. Secondary: all lineages stacked; lymph-only with HLA-DR only; 0.5 blend of PRIMARY with E12; per target; within-lineage r;
paired field-bootstrap CIs vs E12. Provenance: as N114 (run complete, args == twin except holdout_split, OOF rows == source split 2).
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
No new runs (N114 OOF). n120_score.py (pre-registered) -> n120_scores.csv: E12 .70084; lymph-stacked (PRIMARY) .68888 (delta -.0120,
CI [-.0182, -.0057]); all-lineage .67534; lymph HLA-DR only .70028 (b10 .70636 vs .71077, b01 .69421 vs .69091); 0.5 blend .69806.
Within-lymph HLA-DR: b01 .160 -> .375 (mechanism of K051 confirmed for draw 1), b10 .240 -> .145 (the draw-1-fitted routing hurts draw 0);
other lymph targets mostly drop (grp:CD45 b01 .249 -> .115, CD19 b10 .479 -> .371). Verdict FLAT (kill rule not met; primary far below bar).

## Outcome
<!-- on close: bin/effect.sh -->
FLAT by the pre-registered three-way rule (kill clause not met: b01 within-lymph HLA-DR rose), but the primary is clearly below E12
(-.0120 [-.0182, -.0057]) -> labelled WORSE for the GOAL. Mechanism of K051 confirmed for b01 (HLA-DR within lymph .160 -> .375) and
reversed for b10 (.240 -> .145); the other lymph targets lose. Plot plots/goal-n120-sets_2026-12-08_1921.png; data n120_scores.csv,
n120_within_lineage.csv, n120_goal_long.csv. Next idea (not pre-registered): route only relations that hold in BOTH draws' held-out data.

## Outputs
<!-- files in .agent-research/results/N120-slug/ + external absolute paths -->

## Next
