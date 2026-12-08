# N102 · Review 2: LF->MK GOAL .6967 vs .70 after 5 more flat attempts (N096 N098 N099 N100 N101); single-model gains do not reach the ensemble

type: review · date: 2026-11-29 · status: done
goal_effect: pending · scale: ?

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N102 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N102  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N102-slug/ + external absolute paths -->

## Next

## Shared assumption
All 5 attempts (N096 N098 N099 N100 N101) assumed a new training signal or output structure learned from the same two draws can move
the 8-member ensemble; the one clear single-model gain (N099 student +.0086) is a distillation of E8 and vanishes inside it.

## Diagnosis (results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/diagnosis.md, revised)
Same-family ensemble growth is not identified: two equally good fits to the 8 subset means give asymptotes .7000 and .7032
(gate XF4/XF1), so more same-family members are neither ruled in nor out; 9th members from E8's own signal change GOAL by <= +-.0015 (paired SD .00036);
the deficit is a shared bias on CD19/HLA-DR/CD56; absolute GOAL SD .009 vs paired changes resolvable.

## Agents
codex ideas + diagnosis red-team; Claude outsider, assumption breaker (ab_data/), literature (ensemble saturation, distillation, power).

## Portfolio
N103 module (ConvNeXt-B 200-ep SSL members, ~30 GPU-h, running), N104 paradigm (input-view members, running), N105 knob (rep0 pooled
labels out of b10 training), N106 analysis (bias vs label-noise reference). Parked -> TODO.md.

## Needs the user (review #2 without progress)
Re-scopings R1-R4 in ideas.md: rep0 label-QC re-base, GOAL with CI + paired accept rule, noise-ceiling-normalised score, new isolations.
