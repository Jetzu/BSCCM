# N117 · Drop the draw-0 gate (cell-class) loss from the b01 L plain fine-tune (--w-cls 0; gates exist only on draw-0 'all' cells, so supervision is direction-asymmetric)

type: exp · date: 2026-12-08 · status: open
goal_effect: pending · scale: knob

## Goal

## Plan
PRE-REGISTERED 2026-12-08 12:22:43 CET before any N117 job (review N113 portfolio, knob; Codex idea 4). The cell-class CE (w_cls .5, 3 + 10 gates)
is active only when training on draw 0 (gates exist for 10,161 draw-0 'all' cells; K002), i.e. only in b01, which carries the b01
HLA-DR / grp:CD45 deficit. Run: n117_cnxl_plain_wcls0_s0_b01 = n110_cnxl_plain_s0_b01 recipe (seed 0) with --w-cls 0. 1 x 1 GPU (~40 min).
b10 is unaffected by w_cls (no gates in draw 1) and is not rerun.
PRIMARY (screen): single b01 GOAL > .6798 (= mean + 2 sd of the 8 L plain seeds on b01: .6704 + 2 x .0047, sample sd, N112 n112_scores.csv).
Kill: single b01 <= .6704 (8-seed b01 mean). Secondary: paired vs control n110_cnxl_plain_s0_b01 (.6656); per target (HLA-DR, grp:CD45,
CD19, CD56, CD123); E12 with the L plain s0 b01 member replaced. If the screen passes: rebuild every b01 member with --w-cls 0 (new item).

## Changes
Job 1583736 (n117_submit.sh) CANCELLED 2026-12-08 ~19:26 CET before start (deliberate: cluster move; sacct Start=None).
Not run; pre-registration stands. Resubmit with n117_submit.sh (HANDOFF_2026-12-08.md Part C).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N117 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N117  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N117-slug/ + external absolute paths -->

## Next
