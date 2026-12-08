# N106 · Bias vs label-noise reference: models trained with BOTH draws' training-split fields (sees test-draw labels by design, never a member), scored on the GOAL cells vs E8

type: analysis · date: 2026-12-04 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal
Review N102: decide whether the shared bias on CD19/HLA-DR/CD56 is a draw mapping learnable from the test draw's labels (then only more draws or a label change can help) or label noise (then .70 is at the label ceiling).

## Plan
PRE-REGISTERED 2026-12-04 before any N106 run. MEASUREMENT ONLY (uses test-draw labels by design; never an ensemble member, never a
GOAL claim). Reference = n051_v10_base recipe with --protocol fov (train on split-0 fields of BOTH draws, evaluate split 2 = exactly the
GOAL test cells of both draws), seeds 0 and 1, mean of the two; SSL init n031_ssl_aug_ex0. Score per direction on the GOAL cells
(draw 0 cells = b10 test, draw 1 cells = b01 test) vs E8 and vs n051 single. Decision rule: reference b01 >= E8 b01 + .02 -> the deficit
is a draw mapping learnable only from that draw's labels (inductive model work cannot close it; recommend new isolations / re-base);
<= E8 + .005 -> E8 is at the label ceiling of these test labels. In between: mixed. Per-target split for CD19/HLA-DR/CD56.

## Changes

## Evidence
Jobs 1545168/1545169 (runs/n106_ref_fov_s0/s1; protocol fov = split-0 fields of BOTH draws; eval = split 2 = the GOAL cells).
n106_scores.csv, GOAL per direction: E8 b10 .7066 / b01 .6869; reference (2 seeds) .6983 / .7188 (single seed .7011 / .7112);
n051 inductive single .6867 / .6592. Per target b01 (E8 -> reference): HLA-DR .448 -> .581, CD56 .582 -> .620, grp:CD45 .662 -> .709,
CD19 .359 -> .346; b10: HLA-DR .520 -> .576, grp:CD45 .784 -> .855, CD19 .364 -> .321. Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal-per-direction_2026-12-04_1038.png

## Outcome
DECISION (pre-registered rule) fired: reference b01 .7188 >= E8 + .02 (+.032). CORRECTED after the gate red-team (b430310db0b03b1e,
XF1/XF2/XF3/AF1/AF2, reproduced): the reference differs from the inductive models in data volume (317,935 vs 127,946 cells; 12,410 vs
4,990 steps) and its SSL init saw draw-1 images incl. the b01 test cells, so "learnable only from draw-1 labels" is NOT isolated; CD19
is not at a fixed ceiling (.33-.41 across models); b10 per target the reference beats E8 on HLA-DR/grp:CD45. Matched control: N109.
Measurement only (n/a).
<!-- then (registered projects with paper/): paper.sh si-add N106  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N106-slug/ + external absolute paths -->

## Next
