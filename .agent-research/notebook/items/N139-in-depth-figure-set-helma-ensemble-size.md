# N139 · In-depth figure set (Helma): ensemble size and diversity, encoder families, training dynamics, within-cell-type performance, FOV/slide uncertainty, calibration, label supply

type: writing · date: 2026-12-11 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal
User request (12-11): "make a lot more figures, that also show other stats and go more in depth". Complement N138 (overview) with in-depth LF->marker figures from data restored on Helma; no new training.

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->
Codex (gpt-6.2-sol) writes collect.py + make_figures.py from brief.md (11 figure ideas S1-S11); Claude checks visually; rev1 brief for fixes; agy gate (review + red-team); land deliverables, then records.

## Changes
- results/N139-*/scripts/collect.py (22 provenance CSVs in data/ after rev2) and scripts/make_figures.py (10 pfig folders, paper + slide) by Codex; import N138 helpers from ~/BSCCM/figures/current.
- rev1 (Claude visual check, 4 fixes): S8 (per-slide figure) retired and S7b per-field r replaced (median 6 labelled cells per marker-field); S7b = mean residual + 1,000 field-bootstrap CIs (82-396 fields per resample); S4 shows mean8 + min8, S5 CD19 / HLA-DR / CD56; S6 keeps only the 3 common-11 pooled readouts (K019: draw-1 CD123/HLA-DR/CD14 fail QC).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
- E12 rebuilt from archived member predictions = common-11 .700836859738 (archived .70084); all CSVs carry source columns.
- Gate round 1 FAIL f85cf378 (agy + claude/sonnet): CF1 top CD19 decile over/under-prediction claim, CF2 "CD56 falls in all families" - both reproduced by Claude (top-decile field-bootstrap CI b10 [-0.05, 0.29], b01 [-0.21, 0.06]; Cytoland CD56 1/2 seeds decline, shifts < seed sd). Fixed in rev2 with CF3, CF5, AF1-3; CF4 (stars at n = 2) rejected (pfig rule: stars whenever >= 2 values; n stated). Round 2 PASS bee1ae6f, 2 open nits (CD56 wording vs 0.0101 sd; 0.006 vs 0.0065 rounding).
- Key numbers: median min8 .314 (1 member) -> .366 (5) -> .372 (12); mean8 .635 -> .668; member residual r .88-.97. ConvNeXt-L common-11 .678 vs best ViT .655, family tests ns (n = 2 seeds; ConvNeXt-L n = 8). Pooled CD16 r .88 all cells vs <= .34 within gate classes. Predictions compressed for all 8 markers (CD19 slope .10-.19). Train label count vs r: Spearman rho .09 (n = 16). CD123 widest field-bootstrap CI (.30-.82, b10); mean residual sign flips by draw (HLA-DR +.18 / -.11). mean8 changes <= .0031 over epochs 8-10.

## Outcome
<!-- on close: bin/effect.sh N139 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N139  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->
n/a (measurement): 10 in-depth figure folders delivered (S1-S10); ensembles beyond ~5 E12 members add <= .0065 median min8; within-class cell-type signal is weak (pooled CD16 .88 vs <= .34 within class); predictions compressed for all markers. No GOAL change. si: yes

## Outputs
<!-- files in .agent-research/results/N139-slug/ + external absolute paths -->
- results/N139-in-depth-figure-set-helma-ensemble-size/: figures/ (10 folders BSCCM_{ensemble_size, ensemble_size_residuals, encoders, training_dynamics, training_dynamics_markers, celltype_within, uncertainty, calibration, calibration_deciles, labels}; paper + slide PNG/SVG, json, md), data/ (22 CSVs), scripts/collect.py + make_figures.py, HANDBACK.md, briefs. Commit 2894a39.
- Copy: ~/bsccm_deliverables/figures/indepth/.

## Next
- Open nits from round 2 (CD56 wording, 0.006 rounding); ViT bars in S3b share sky with E14-wcls0 in S1a.
- Per-cell E14-wcls0 / B400 predictions are not on Helma: ensemble-size curves use E12 only.
