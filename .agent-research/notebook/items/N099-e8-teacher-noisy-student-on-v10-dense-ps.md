# N099 · E8-teacher noisy student on v10: dense pseudo-labels for unmeasured targets of every source cell, ResNet-50 student as E8 member (N095 portfolio, knob)

type: exp · date: 2026-11-29 · status: open
goal_effect: pending · scale: knob

## Goal
N095 portfolio (knob): densify supervision in the weaker-coverage direction with the record ensemble as teacher.

## Plan
PRE-REGISTERED 2026-11-29 before any N099 run. Teacher = E8 (N085 definition) predictions on the SOURCE-draw training rows of each
direction (single-marker models' features.npz P from N098 dumps; pooled targets from the panel models via --dump-train-preds;
composites = tpfov singles + panel pooled, 2-seed members averaged). Pseudo labels = common-11 columns where the cell lacks a real
label (train_lf.py --pseudo, w .3, the N040 implementation). Student = n051_v10_base recipe (ResNet-50, n031 SSL init of the
training draw, v10 targets, 10 ep, lr 5e-4, bs 256, w_cls .5), seed 0, both directions (~1.3 GPU-h + ~.5 GPU-h teacher dumps).
PRIMARY: GOAL(E8 + student, 9 equal members) > .7021. Secondary: student alone vs n051_v10_base (.6730), b01 vs b10 gain.
Kill: E9s <= .6967. Expected +.002-.004 (K033: N040 single +.0103, ensemble +.0037 with a .6527 teacher).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N099 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N099  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N099-slug/ + external absolute paths -->

## Next
