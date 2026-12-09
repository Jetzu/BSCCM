# N125 · Review: common-11 GOAL after N110 record .70325 and 6 flat attempts (N111-N121); user focus LF-marker alignment with any external data

type: review · date: 2026-12-09 · status: done
goal_effect: pending · scale: ?
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N125 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
Shared assumption (results/N125-review-common-11-goal-after-n110-record/attempts.md): all 6 attempts assumed the cross-draw error can be removed by changing how a model READS the
single BSCCM source draw (readout, loss, robustness, specialisation); only representation changes (longer in-domain SSL) ever moved the goal.
Diagnosis (results/N125-review-common-11-goal-after-n110-record/diagnosis.md) BROKEN in its specific form by the red-team (agents/redteam.md F1/F2/F11, reproduced in verify_slide_offsets.md):
one slide per marker per draw (draw = slide = staining session), within-draw replicates differ more than draws (grp:CD45 .881 vs .578),
N106/N109 oracle trained on the test slide; best-of-arms incl. that oracle .7208 -> draw/slide shift explains <= ~.018 of the .097 gap to .80.
Label uncertainty (label_agreement.md): CD19 extractions with different background models agree r .24-.43, CD56 .67-.76, draw-1 HLA-DR .76;
these targets sit at .36-.63 under every arm -> .80 very likely unreachable on the current metric; user ruling requested 2026-12-09
(labels / target set / external multi-marker goal).
Agents: outsider.md, assumptions.md (+.80 addendum), redteam.md, lit_neighbours.md, scout_data.md (lit_crossdonor.md pending).
Portfolio (results/N125-review-common-11-goal-after-n110-record/ideas.md): N126 analysis (label-reliability ceiling, gate), N127 module (external marker co-expression prior on E14 outputs),
N128 paradigm (source-decomposed multi-source training, S-BIAD452 leave-one-donor-out first), N129 module (SSL corpus diversification),
N130 knob (N117 follow-up). Rejected: CLIP/BLEEP contrastive alignment (HESCAPE negative under patient splits), naive pooled external
trunk (N081). Parked to TODO: oracle without test slides, generative inversion, physics augmentation.
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N125 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N125-slug/ + external absolute paths -->

## Next
