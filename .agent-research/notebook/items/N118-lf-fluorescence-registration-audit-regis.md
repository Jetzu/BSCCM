# N118 · LF-fluorescence registration audit + registered tight-aperture marker labels (label-side alignment; QC vs v10 with a mis-registered negative control; adoption = user re-base ruling)

type: analysis · date: 2026-12-08 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal

## Plan
PRE-REGISTERED 2026-12-08 18:26:41 CET (user 2026-12-08: "focus on improving the alignment between the labelfree images and the markers").
Facts: labels = the BSCCM authors' NMF-unmixed per-cell values (bsccm_sm.parquet *_model_unmixed), whose foreground is the sum over the circle
inscribed in the 128 x 128 crop (~128 px diameter, centre from qDPC blob finding; BSCCM paper S1.3) minus a slide-level LOWESS background;
a lymphocyte covers ~20-30 px -> background-model error is amplified ~ circle/cell area; fluorescence is offset from LF by a per-channel
instrument shift of ~0-7 px (N074 red-team, reproduced). A naive unregistered tight disk correlates poorly with v10 (scratch probe, CD19
R10 r -.28/-.04) -> registration first.
Steps (CPU; Codex writes scripts in codex/, Claude reviews and runs): (1) per (slide, fluorescence channel) translation between the LF cell
(qDPC phase) and the fluorescence image from bright antibody-positive cells; (2) per-cell LF cell mask (phase), shifted by the channel offset;
(3) per channel foreground = sum in the registered (dilated) mask, background = local annulus median x area (neighbour masks excluded);
(4) unmixing as the authors (2 spectra for single-antibody slides, 4 for 'all'), spectra from positive-minus-negative population means;
(5) asinh with the v10 per-marker cofactor rule; same per-slide normalisation as v5/v10.
QC (decided before results; GOAL cells = split 2 of both draws): new labels count as BETTER ALIGNED if for >= 3 of CD19, CD56, HLA-DR, CD3
in BOTH draws (a) the between-FOV share of label variance drops vs v10 and (b) the frozen all-19 ensemble's r with the new label exceeds its
r with v10 by >= .03, AND (c) a negative control built with the registration offset negated does NOT show (b). Report: per-target r, FOV
shares, split-half (pixel checkerboard) reliability, positive-negative separation within predicted lymphocytes.
Consequence: a GOAL label re-base needs a USER RULING (rule K030/N051: same model re-scored on both label sets, never counted as progress);
meanwhile the new labels may be used as TRAINING labels (separate pre-registered exp).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
Codex (gpt-6.2-sol, delegate, CPU 48 cores, local) wrote n118_register.py / n118_extract.py / n118_qc.py and ran the SAMPLE pass
(88,000 calibration + 18,920 GOAL split-2 rows; 18,907 usable phase masks). Registration: 132 slide x channel translations on 22 slides,
integer shifts -2..+1 px (y), -1..+6 px (x), no peak at the +-12 px bound, all 95 % intervals <= 4 px wide. Registered apertures 3,049-3,780 px
(24-29 % of the inscribed 128-px circle).
QC vs pre-registered bar (codex/sample/qc_decision.csv): 0/4 markers pass in both draws (bar 3/4) -> NOT MET.
Ensemble (frozen all-19) Pearson v10 / registered / sign-reversed:
| draw | CD19 | CD56 | HLA-DR | CD3 |
| 0 | .390/.524/.488 | .488/.378/.305 | .527/.661/.662 | .822/.716/.721 |
| 1 | .409/.299/.282 | .576/.631/.656 | .448/.454/.451 | .769/.810/.813 |
Between-FOV share drops in 6/8 (CD19 .61->.25 / .47->.20; CD56 .42->.21 / .36->.17; HLA-DR b01 .26->.12); split-half reliability .86-.99.
Every registered gain >= .03 is matched by the sign-reversed control -> registration is NOT the lever (shift << aperture).
Pooled draw 1: CD45 .661 -> .393, CD16 .786 -> .404 (exploratory, outside the QC; cause unresolved: 4-spectrum solver or the v3 MAD-floor normalisation (README: unstained MAD hit the 1e-6 floor for some pooled groups); gate CF2).
First-hand reproduction (Claude, scratch script = all-19 recipe of n114_score.py): CD19/HLA-DR/CD3 numbers identical to Codex's.
Claude follow-up (n118_within_fov_check.csv): within-FOV (FOV-centred) r, v10 vs registered: CD19 .586->.547 (b10), .570->.339 (b01);
CD56 .578->.371 / .663->.633; HLA-DR .518->.659 / .490->.457; CD3 .843->.754 / .778->.814; label-label r(v10, registered) only .27-.90.
[WITHDRAWN 2026-12-08, see Outcome: Pearson on the mis-scaled labels; rank check disagrees] -> per cell, the authors' v10 labels are as well or BETTER aligned with the LF images in 6/8 cases; the pooled CD19-b10 gain is the removal
of FOV offsets, not better cell-level correspondence.

## Outcome
<!-- on close: bin/effect.sh N118 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
FAIL on the pre-registered QC (0/4 vs 3/4). Registration is not the lever: misregistration <= 6 px against a ~60-px aperture, and the
sign-reversed control matches the registered labels on every metric. The tight-aperture labels themselves are UNRESOLVED (gate
c9232f67 AF1/CF1/CF3, reproduced): the extraction applied v10's per-pixel-mean cofactors (500/150) to integrated sums ~3,500x larger,
so all cells sit in the asinh log regime and the authors' L1 unmixing penalty is ~1e-5 of the signal; and model-based r favours v10
because every member was trained on v10. Transform-invariant check (n118_spearman_check.csv, within-FOV Spearman of the all-19 ensemble):
tight-aperture higher in 5/8 (CD19 b10 .231 -> .682; HLA-DR .648 -> .679 and .560 -> .626; CD56 b01 .447 -> .572; CD3 b01 .636 -> .688),
equal in 1 (CD3 b10), lower in 2 (CD56 b10 .601 -> .379; CD19 b01 .299 -> .074). The earlier Pearson-based statement ('v10 as well or
better aligned in 6/8', 'adds per-cell noise', 'label side exhausted') is WITHDRAWN. Follow-up: scale-matched re-extraction (N121).
Neighbours: no other evaluation cell (split-2, same FOV) within 90 px of an evaluation cell; other catalogued cells and uncatalogued objects not checked (gates AF2, bc525c50 CF2).

## Outputs
<!-- files in .agent-research/results/N118-slug/ + external absolute paths -->
codex/{n118_register.py,n118_extract.py,n118_qc.py,README.md,registration.csv,calibration_rows.npy}; codex/sample/{qc_*.csv,labels.npz,spectra.csv,normalization.csv,chunks/};
n118_within_fov_check.csv + n118_verify_within_fov.py (Claude check); n118_neighbour_probe.py(.csv) (no other EVALUATION cell within 90 px); n118_spearman_check.py(.csv) (gate F1 check, rank metrics).

## Next
Model-side alignment: N114 (cross-head stacker), N116 (lineage specialists for B-vs-T identity), N115 (DSU). N121: scale-matched re-extraction (integrated sums / inscribed-circle area before unmixing) + rank-metric QC.
