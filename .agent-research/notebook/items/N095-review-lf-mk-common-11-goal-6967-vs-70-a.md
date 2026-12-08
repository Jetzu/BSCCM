# N095 · Review: LF->MK common-11 GOAL .6967 vs .70 after 5 flat attempts (N087 N090 N091 N093 N094)

type: review · date: 2026-11-27 · status: done
goal_effect: pending · scale: ?

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N095 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->

## Outputs
<!-- files in .agent-research/results/N095-slug/ + external absolute paths -->

## Next

## Shared assumption
All 5 attempts assumed the per-cell label is a fixed, correct target and that the gap lives in the image->prediction mapping
(representation, decoder, fine-tuning, ensemble variance) - not in the draw-specific coverage/labels of the weaker direction, and not in
how outputs relate to each other.

## Diagnosis (results/N095-review-lf-mk-common-11-goal-6967-vs-70-a/diagnosis.md, revised after the red-team)
Gap .0033 to .70 (record bar .7021). b10 .7066 already > .70; the deficit is b01 (.6869). Slide offsets / censoring refuted as the
ceiling (oracles .6971-.7020). Competing account that fits all attempts: b01 SOURCE COVERAGE (128k vs 269k rows, fewer fields per
target; N082 +.018 from doubling rows) plus a rep0 within-slide label artefact on grp:CD45 (.579 vs .884) that caps every inductive
model. Test-set FOV-bootstrap SD of GOAL .0092: .70 is inside the test noise (38 % of resamples put E8 >= .70).

## Agents
lit_sota (no published cross-batch BSCCM r; DeepIFC CD3 AUROC .959, CD19 .800 verified first-hand), lit_neighbours (no inductive fix
for group-level label shift beyond what was tried; correlation matching on means is known to fail), assumption_breaker (oracles above,
rep0, bootstrap SD, data in agents/ab_data/), outsider (noisy-label likelihood, physics aug, dense pseudo-labels, image head, more donors),
codex ideas (6) + diagnosis red-team (source-coverage account). ideas.md ranks 12 ideas.

## Portfolio
N099 knob (E8-teacher noisy student), N100 module (field-balanced supervision), N101 paradigm (Wright-morphology auxiliary,
falsifier first). ~6 GPU-h total. Parked ideas -> notebook/TODO.md.

## Rejected / needs the user
Rep0 label-QC re-base (E8 -> .7068/.7090, not progress), GOAL with bootstrap CI, fluorescence re-unmixing (re-base) -> user rulings.
Transductive test-time adaptation and per-slide test standardisation declined (inductive rule).
