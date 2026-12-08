# N116 · Lineage-specialist cascade: ConvNeXt-L specialists trained only on source cells of one predicted lineage (lymph zoom 2, gran, mono), blended 50/50 with E12 per gated test cell

type: exp · date: 2026-12-08 · status: open
goal_effect: pending · scale: paradigm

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

## Outcome
<!-- on close: bin/effect.sh N116 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N116  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N116-slug/ + external absolute paths -->

## Next
