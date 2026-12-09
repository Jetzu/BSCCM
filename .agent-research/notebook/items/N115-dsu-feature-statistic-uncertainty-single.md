# N115 · DSU feature-statistic uncertainty (single-source DG, ABRA-lite) on the ConvNeXt-L plain recipe as a new member: per-channel mean/std perturbation after stages 2,3

type: exp · date: 2026-12-08 · status: done
goal_effect: flat · scale: module · value: 0.70092

## Goal

## Plan
PRE-REGISTERED 2026-12-08 12:20:04 CET before any N115 job (review N113 portfolio, module). Hypothesis: single-source domain generalisation by
feature-statistic uncertainty (DSU, Li et al. ICLR 2022; ABRA arXiv 2603.05622: RxRx1-WILDS OOD 28.7 ERM -> 32.9 DSU -> 39.6 ABRA, verified
first-hand) reduces the member-shared draw-shift error; input-space physics augmentation did not (N041 +.0025).
Runs: n115_cnxl_plain_dsu_s0_{b10,b01} = the N110 L plain recipe (from n110_cnxl_plain_s0_<d>, seed 0 = same seed and data order as
the control) + --dsu 0.5 --dsu-stages 2,3 (bsccm/dsu.py; training only). 2 x 1 GPU (~35-50 min).
PRIMARY: GOAL(E12 + DSU member as 13th member) > .7021. Kill: single DSU GOAL <= .6785 (mean of the 8 L plain seeds, N112) -> dead.
Secondary: single vs paired control n110_cnxl_plain_s0 (.67679) and vs the 8-seed distribution (sd .0033; > mean + 2 sd = .6851 counts as a
single-model gain); per target (CD19/HLA-DR/CD56/CD123, b01 grp:CD45); residual correlation with the L plain s0 member; E12 with the L plain
member replaced by the DSU member. Expected: +.000-.004 single; ensemble gain only if residual r with L plain < .95.
AMENDMENT 2026-12-08 17:57:51 CET (gate XF10, before any N115 job): an extra member adds value at any weight, so PRIMARY also requires
GOAL(E12 + DSU) > GOAL(E12 + fresh L plain s4 as the 13th member) (ordinary-member control); DSU probability is per hooked stage call
(stages 2 and 3 at p .5); the coin is reseeded per epoch (resume-safe).

## Changes
Jobs 1583734/1583735 (n115_submit.sh) CANCELLED 2026-12-08 ~19:26 CET before start (deliberate: cluster move; sacct Start=None).
Not run; pre-registration stands. Resubmit with n115_submit.sh on the new cluster (HANDOFF_2026-12-08.md Part C).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

RUN (JURECA, N123 job 15984137, 2026-12-09): runs/n115_cnxl_plain_dsu_s0_{b10,b01}. `python3 -I n115_score.py` (n115_scores.csv,
n115_per_target.csv, n115_resid_corr.csv). PRIMARY: GOAL(E12 + DSU) .70092 vs bar .7021 and control E12 + L plain s4 .70110: DSU - control
-.00018 [-.00090, +.00049]. Single DSU .67295 vs paired s0 .67679 and 8-seed mean .67846 (sd .00365). Residual r with L plain s0 .95-.98
(like an ordinary seed, .93-.98).

## Outcome
<!-- on close: bin/effect.sh N115 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N115  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->
KILL: feature-statistic uncertainty (DSU) adds no domain robustness; single below the seed mean, ensemble = ordinary 13th member.

## Outputs
Plot: .agent-research/plots/common-11-r_2026-12-09_0848-2.png (data: .agent-research/results/N115-dsu-feature-statistic-uncertainty-single/n115_plot.csv; b10/b01 as paired points)
<!-- files in .agent-research/results/N115-slug/ + external absolute paths -->

## Next
