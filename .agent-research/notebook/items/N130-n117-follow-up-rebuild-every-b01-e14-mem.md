# N130 · N117 follow-up: rebuild every b01 E14 member with --w-cls 0 (pre-registered in N117)

type: exp · date: 2026-12-09 · status: done
goal_effect: flat · scale: knob · value: 0.3908
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 08:58 CET before any N130 job (review N125 portfolio, knob; pre-registered follow-up of N117).
N117: the draw-0 gate (cell-class) CE loss costs the b01 L plain member ~.019 single GOAL (.66559 -> .68425 without it, one seed;
CD19 +.11). Gates exist only on draw-0 'all' cells, so w_cls acts only in b01. Change: rebuild EVERY b01 run that enters E14 (27 runs:
E8's n048 base/zoom2, n053 cytoland, n063 tpfov/panel s2/s3, n065 tpfov/panel z2/cyto, n083/n084 cnxs plain, n085 cnxs tpfov/panel;
N103 cnxb plain s0/s1, tpfov, panel; N110 cnxl and cnxb4 plain s0/s1, tpfov, panel) with --w-cls 0, recipe otherwise identical
(N099 n099_cmd.py from each run's result.json; runs whose w_cls is already 0 are skipped and kept). b10 unchanged.
Scorer: E14 composition of n110_score.py with each b01 run swapped for its n130_*_wcls0 twin.
PRIMARY: GOAL(E14-wcls0) > .7087 (= best .70325 + 2 x .0027). Kill: GOAL(E14-wcls0) <= .70325 (E14).
Secondary: b01 GOAL per member (paired with its own w_cls .5 twin), sign test over members, per-target deltas (CD19, CD123, HLA-DR),
MM3. Expected: +.002-.004 (N117 member gain .019 diluted by ensemble averaging; N117 one-member swap +.0007).
Compute: 27 x ~0.5-1 GPU-h = ~20 GPU-h on dc-hwai (7 nodes x 4 GPUs) under the standing 2026-12-04 compute instruction.

## Changes
NOTE 2026-12-09 (after this pre-registration): GOAL re-based by the user to min-over-8-markers r >= .80 from a shared LF latent (GOAL.md; E14 baseline .376 = CD19). The pre-registered PRIMARY above stays the verdict rule; the new metric (min/mean/count >= .8 per marker) is reported and used as the effect.sh value.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

RUN (JURECA dc-hwai, jobs 15984501-15984507, 27 x 1 H100, all exit 0, 2026-12-09; results/N130-n117-follow-up-rebuild-every-b01-e14-mem/jobs.txt): runs n130_<run>_wcls0_b01; recipes =
source run args except w_cls 0.5 -> 0 (checked: the only key differing among keys present in both; other differences are options added
to train_lf.py after the source run, at their defaults); n_train 127,946 and 10 epochs for every run, identical to the sources.
Scored with `python3 -I BSCCM_score_cc.py` (results/N130-n117-follow-up-rebuild-every-b01-e14-mem/n130_scores.csv, n130_per_marker.csv, n130_members_b01.csv).
PRIMARY: GOAL(E14-wcls0) .70703 (b10 .71288 unchanged / b01 .69363 -> .70118) vs bar .7087 -> FLAT (E14 .70325 < x <= .7087).
b01 GOAL delta +.00755, paired field bootstrap 95 % [+.00186, +.01348] (2000 resamples); members improved 11/14 (one-sided sign test
p .029; worse: comp_base -.008, comp_z2 -.007, cytoland -.0005; plain members gain most: cnxs +.021, cnxb +.021, L/B400 +.011).
New GOAL metric (per marker, mean of directions): CD19 .376 -> .391, CD123 .635 -> .645, HLA-DR .491 -> .498, CD56 .543 -> .546, CD45
.782 -> .785; min8 .376 -> .391 (< 2 x noise .0175), mean8 .672 -> .677.

## Outcome
<!-- on close: bin/effect.sh N130 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
FLAT on the pre-registered rule (.70703 <= .7087), but a REAL b01 gain (CI excludes 0; 11/14 members): the draw-0-only cell-class
loss hurts cross-draw transfer. Adopt w_cls 0 for every future b01 model (the loss only acts on draw-0 'all' cells). E14-wcls0 is the best
legacy-metric ensemble (.70703). On the per-marker goal the gain (+.015 on CD19) is below noise.
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N130 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
Plot: .agent-research/plots/per-marker-r_2026-12-09_0945.png (data: n130_plot.csv; per-marker r, markers paired)
<!-- files in .agent-research/results/N130-slug/ + external absolute paths -->

## Next
