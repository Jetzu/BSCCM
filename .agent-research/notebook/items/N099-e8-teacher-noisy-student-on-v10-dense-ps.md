# N099 · E8-teacher noisy student on v10: dense pseudo-labels for unmeasured targets of every source cell, ResNet-50 student as E8 member (N095 portfolio, knob)

type: exp · date: 2026-11-29 · status: done
goal_effect: flat · scale: knob · value: 0.6966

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
Jobs 1491340 (10 panel train-pred dumps + teacher; teacher rows b10 269,283 / b01 127,946, 8 members), 1491341/1491342 students
(/hnvme/workspace/v181bb10-bsccm/runs/n099_student_<d>); Codex red-team (N100 codex_rt/redteam.md): teacher = N085 members() exactly,
pseudo masking 0 overlap with measured labels / eval rows. Scorer n099_score.py (pre-registered; path made absolute before running).
| set | b10 | b01 | GOAL | MM3 |
| E8 (N085 record) | .7066 | .6869 | .6967 | .7856 |
| E8 + student (PRIMARY) | .7069 | .6864 | .6966 | .7846 |
| student alone | .6953 | .6678 | .6816 | .7655 |
| n051_v10_base (control) | .6867 | .6592 | .6730 | .7563 |
Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal_2026-11-29_0942.png

## Outcome
PRIMARY KILLED (E8 + student .6966 <= .6967): a student distilled from E8 adds no diversity to E8. SECONDARY: the student alone is
the best single model so far, .6816 vs its exact-recipe control .6730 (+.0086 = 3.2 x noise, +.0086 in BOTH directions; previous best
single model .6784, N063 composite) -> dense E8 pseudo-labels are a strong single-model recipe (K033 confirmed on v10 with a stronger
teacher: +.0103 then, +.0086 now). Use: compact single-model release / starting point; replicate with a 2nd seed before claiming.
<!-- then (registered projects with paper/): paper.sh si-add N099  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N099-slug/ + external absolute paths -->

## Next
