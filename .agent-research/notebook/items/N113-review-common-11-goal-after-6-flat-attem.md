# N113 · Review: common-11 GOAL after 6 flat attempts (N106-N112 era; E12 .7008 vs record .6967 bar .7021)

type: review · date: 2026-12-08 · status: done
goal_effect: pending · scale: ?

## Goal
Stall breaker (REVIEW DUE, 6/5; third review without progress): find why N103-N112 did not beat .6967 + 2 x noise and launch a portfolio.

## Plan
Look back (attempts.md, declined.md) -> diagnosis (n113_diag.py, diagnosis.md) -> 6 agent reports (agents/: 2 literature, assumption
breaker, outsider, Codex ideas, Codex diagnosis red-team) -> synthesis (ideas.md) -> portfolio N114-N117.

## Changes

## Evidence
Shared assumption (attempts.md): all 6 attempts assumed the remaining error is member variance / encoder capacity of the same regression on
the same labels and inputs. Measured (n113_diag.py, n113_per_target.csv, n113_boot_all19_vs_E8.csv): all 19 current members vs E8 record
+.0050 (bootstrap mean .0053), paired field bootstrap 95 % [+.0011, +.0096] -- resolvable as a paired change, .0004 below the absolute bar.
Per target (all19): CD19 .41/.39 (b01/b10), HLA-DR .45/.52, CD56 .58/.49, CD123 .63/.61, grp:CD45 b01 .66 vs b10 .78; others .73-.92.
Red-team (agents/codex_diag_redteam.md, reproduced): correlated members + an absolute bar explain the stall as well as a draw-shift bias;
my '.7195 parity' was a one-sided oracle (literal parity .7096). Assumption breaker (verified first-hand, n113_verify_ab.txt): one slide
per single-marker target per draw; HLA-DR within predicted lymphocytes r .17/.15 (B-vs-T identity missing), CD19 within lymph .50/.54;
CD19/CD56 error mostly label FOV variance; test-fitted cross-head ridge ceiling ~+.016. Within-lymph oracle (n113_lymph_ceiling.csv):
r .5 -> GOAL .7065, r .7 -> .7353. Literature (verified first-hand): no published cross-donor gain for label-free marker prediction;
ABRA/DSU feature-statistic uncertainty RxRx1-WILDS OOD 28.7 -> 32.9 (DSU) -> 39.6 (ABRA); BSCCM S1.5: draw-1 all-antibody CD19 at
35 % antibody, LED119 brightness differs between batches.

## Outcome
Diagnosis: member-shared error, model-side on HLA-DR (B/T identity) and b01 grp:CD45, label-side on CD19/CD56; plus an acceptance rule
that cannot resolve gains < .0054 that the paired test resolves. Portfolio (pre-registered 2026-12-08): N116 paradigm (lineage-specialist
cascade, wild bet), N114 module (source-OOF cross-head stacker), N115 module (DSU), N117 knob (w_cls 0 on b01). Rejected: physics
augmentation (N041), slide-conditional heads (one slide per target), V-REx/GroupDRO, neighbour context. Re-scopings for the user: paired
acceptance rule, replicate-QC scoring, noise-ceiling-normalised score.

## Outputs
results/N113-review-common-11-goal-after-6-flat-attem/: attempts.md, declined.md, diagnosis.md, ideas.md, n113_diag.py, n113_per_target.csv,
n113_boot_all19_vs_E8.csv, n113_verify_ab.py/.txt, n113_lymph_ceiling.py/.csv, agents/ (6 reports + ab_data/), codex/ (runs, briefs, redteam scripts).

## Next
N114-N117 (portfolio); N110 B400 arm still running (E14).
