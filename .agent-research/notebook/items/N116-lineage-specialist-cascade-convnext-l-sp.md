# N116 · Lineage-specialist cascade: ConvNeXt-L specialists trained only on source cells of one predicted lineage (lymph zoom 2, gran, mono), blended 50/50 with E12 per gated test cell

type: exp · date: 2026-12-08 · status: done
goal_effect: worse · scale: module · value: 0.68716

## Goal

## Plan
PRE-REGISTERED 2026-12-08 12:20:04 CET before any N116 job (review N113 portfolio, paradigm = changed decomposition). Hypothesis: one model
for all lineages spends capacity on between-lineage differences; lineage specialists learn within-lineage marker variation (the headroom:
oracle within-lymph r .5 -> GOAL +.005, r .7 -> +.034; n113_lymph_ceiling.csv). N098 lineage heads (same features) were flat: this changes
the features, not the head.
Gate: lineage = argmax of the predicted (grp:CD3/CD19/CD56, grp:CD16, CD14) heads (lymph / gran / mono). Source rows: in-sample predictions
of n110_cnxl_plain_s0_<d> (--dump-train-preds; source only). Test rows: the E12 mean prediction (label-free).
Runs per direction: 3 specialists = the N110 L plain recipe + --train-rows <source rows of that lineage>: lymph with --zoom 2, gran and mono
zoom 1; epochs = min(40, round(10 x N_source / N_lineage)) (about the full run's step count). 6 x 1 GPU (~0.5-1 h each).
Prediction: for a test cell gated lineage c, p' = 0.5 p_E12 + 0.5 p_spec_c (all targets; weight fixed a priori).
PRIMARY: GOAL(cascade blend) > .7021. Kill: the lymph specialist's within-lymph r is <= E12's on BOTH HLA-DR and CD19 in BOTH directions.
Secondary: within-lineage r per target (specialist vs E12); lymph-only blend (gran/mono cells keep E12); blend weight curve (post hoc,
descriptive only). Expected: P(success) ~ .15; payoff up to +.01-.03 if within-lymph r rises toward .6-.7.

## Changes
Jobs 1583761-1583766 (n116_submit.sh) CANCELLED 2026-12-08 ~19:26 CET before start (deliberate: cluster move; sacct Start=None).
Not run; pre-registration stands. Resubmit with n116_submit.sh (needs its rows_*.npy + gate_counts, HANDOFF Part C).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

RUN (JURECA, N123 jobs 15984136 / 15984137, 2026-12-09): runs/n116_cnxl_spec_{lymph,gran,mono}_{b10,b01}. `python3 -I n116_score.py`
(n116_scores.csv, n116_weight_curve.csv, n116_within_lineage.csv, n116_test_gate.csv). PRIMARY: cascade 0.5/0.5 GOAL .68716 (b10 .70274 /
b01 .67159) vs E12 .70084: -.01367 [-.02018, -.00776]. Within-lymph specialist vs E12 (b01): HLA-DR .235 vs .160 (up), CD19 .298 vs .483
(down), grp:CD3/CD19/CD56 .098 vs .394. Weight curve (descriptive, chosen on test -> not a result): w .1 .70192, monotone decline from .2.

## Outcome
<!-- on close: bin/effect.sh N116 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N116  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->
FLAT (pre-registered: lymph specialist not above E12 on HLA-DR and CD19 in both directions): training only on one predicted lineage
loses the between-lineage contrast and is worse than the pooled model; cascade -.014.

## Outputs
Plot: .agent-research/plots/common-11-r_2026-12-09_0848-3.png (data: .agent-research/results/N116-lineage-specialist-cascade-convnext-l-sp/n116_plot.csv; b10/b01 as paired points)
<!-- files in .agent-research/results/N116-slug/ + external absolute paths -->

## Next
