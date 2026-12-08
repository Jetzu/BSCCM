# N121 · Scale-matched tight-aperture labels: N118 re-extraction in the authors' per-pixel-mean units (aperture sums / inscribed-circle area) + model-free QC, full 412k extraction if it passes

type: analysis · date: 2026-12-08 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal

## Plan
PRE-REGISTERED 2026-12-08 19:06:55 CET before any N121 extraction (follow-up of N118 after gate c9232f67 AF1/CF3, reproduced: N118 applied v10's
per-pixel-mean cofactors and the authors' fixed L1 weights to integrated aperture sums ~3,500x larger).
Change vs N118 (only this): aperture sums (full and checkerboard halves) are divided by the inscribed-circle area pi x 64^2 right after
integration, so spectra, L1 weights, floors and the v10 cofactors act in the authors' per-pixel-mean units. Registered offsets as N118
(sign-reversed arm kept for continuity). Codex edits a copy of the N118 scripts in results/N121-*/codex/, runs the SAMPLE (same 18,920
GOAL rows + calibration cohort) and writes an sbatch for the full 412,941-row extraction (CPU job, Claude submits).
QC (model-free PRIMARY; GOAL cells = split 2 of both draws): BETTER-ALIGNED if for >= 3 of CD19, CD56, HLA-DR, CD3 in BOTH draws
(a) between-FOV share of label variance <= v10's, (b) separation AUROC within predicted lymphocytes (released positive examples vs
unselected) >= v10's - .02, (c) split-half Spearman-Brown reliability >= .80. Secondary (biased toward v10: members trained on v10):
pooled and within-FOV Pearson and Spearman of the frozen all-19 ensemble; unit check (fraction of cells with |x / cofactor| < 1 per
marker vs v10; ratio of registered values to the authors' columns for bright cells).
Consequence: pass -> full extraction + a pre-registered training exp (N121 labels as training targets, GOAL still scored on v10) and a
USER RULING on a GOAL re-base; fail -> tight-aperture labels closed.
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
Codex (delegate, gpt-6.2-sol, local CPU 48 workers, no SLURM) copied the N118 scripts to codex/n121_*.py; only change: aperture sums
(full + halves) / (pi x 64^2) right after integration; N118 registration + calibration rows reused. SAMPLE = 18,920 GOAL rows
(18,907 valid masks). Units now match: 100 % of paired cells have |x / cofactor| < 1 for N121 and v10 alike.
PRIMARY QC (codex/sample/qc_decision.csv; reproduced EXACTLY by Claude with independent code, n121_verify.py/.csv):
| draw | marker | FOV share v10 -> N121 | AUROC v10 -> N121 (pos/neg lymph) | pass |
| 0 | CD19 | .608 -> .292 | .724 -> .751 (51/206) | yes |
| 0 | CD56 | .422 -> .256 | .984 -> .982 (19/309) | yes |
| 0 | HLA-DR | .185 -> .184 | 1.000 -> 1.000 (26/419) | yes |
| 0 | CD3 | .255 -> .209 | .991 -> .986 (89/43) | yes |
| 1 | CD19 | .473 -> .164 | .633 -> .529 (15/130) | NO (AUROC) |
| 1 | CD56 | .361 -> .145 | .970 -> .965 (66/456) | yes |
| 1 | HLA-DR | .256 -> .115 | 1.000 -> .954 (15/774) | NO (AUROC) |
| 1 | CD3 | .150 -> .133 | .994 -> .997 (424/281) | yes |
Split-half Spearman-Brown >= .9996 everywhere (passes; suspiciously high, halves share the cell). -> CD56 and CD3 pass in both draws:
2/4 < 3/4 -> FAIL. Secondary (biased toward v10): all-19 pooled Pearson v10 / N121: CD19 .390/.612 (b10), .409/.393 (b01); CD56 .488/.566,
.576/.710; HLA-DR .527/.516, .448/.412; CD3 .822/.835, .769/.778. Draw-1 CD19 Spearman becomes NEGATIVE (-.19 pooled). Bright-cell ratio
of N121 to the authors' unmixed values: CD19 median ~.05-.06 (vs .20-.86 for the other markers; draw-1 HLA-DR .20) -> the tight aperture captures little of
what the authors call CD19 signal; unexplained.

## Outcome
<!-- on close: bin/effect.sh N121 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
FAIL on the pre-registered model-free QC (2/4: CD56, CD3 pass in both draws; CD19 and HLA-DR lose draw-1 separation, each on 15 positive
lymphocytes). Pre-registered consequence: the tight-aperture label line is CLOSED; no full extraction (codex/n121_full.sbatch not
submitted), no training exp, no re-base proposal. Descriptive: scale-matched labels cut FOV-level variance strongly and raise the
frozen ensemble's Pearson for CD19 b10 / CD56 / CD3, so dim-marker labels carry real background-model error (K028/K041) -- but the
tight aperture loses CD19 signal (ratio ~.06) and breaks draw-1 CD19 ranking. Caveat (gate 7e2f21a0 CF4): 'closed' is the consequence of
the pre-registered rule, not independent evidence that N121 labels are worse -- criterion (b) is circular for gate-defined positives
(the released positive flags come from the authors' unmixed values that v10 is built from; v10 AUROC 1.000 for HLA-DR), the two draw-1
failures rest on 15 positives each, and (c) was near-unity (>= .9996) and weakly informative here, since the checkerboard halves share crop-level signal (it can fail, e.g. on noise, but did not). Pooled Spearman of the all-19
ensemble favours N121 for CD56, CD3 and HLA-DR in both draws (e.g. CD56 b01 .261 -> .609; qc_metrics.csv scope=draw), but CD19 b01 turns negative.

## Outputs
<!-- files in .agent-research/results/N121-slug/ + external absolute paths -->
codex/{n121_register.py,n121_extract.py,n121_qc.py,n121_full.sbatch (not submitted),README.md,handback.md}, codex/sample/{qc_*.csv,labels.npz,spectra.csv,normalization.csv}; n121_verify.py/.csv (Claude reproduction).

## Next
