# N127 · External marker co-expression prior in marker space: Cleanet 26-marker + S-BIAD452 learned E[target / other heads] applied to E14 outputs (HLA-DR/CD19 routing)

type: exp · date: 2026-12-09 · status: done
goal_effect: worse · scale: module · value: 0.342
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 09:00 CET before Cleanet HD PBMC.fcs was opened and before any N127 score (review N125 portfolio,
module; user 2026-12-09 'optimal alignment of markers and labelfree images ... all available datasets'; learned external priors allowed).
Mechanism (K051): on test draw 1 the E14 CD19 head tracks lymph HLA-DR better than the HLA-DR head; N114/N120 learned this routing on
draw-0 labels, whose lymph HLA-DR structure differs, and b10 fell (.24 -> .15). Here the routing is learned ONLY from external jointly
measured cells, never from BSCCM labels, so it cannot inherit a draw.
Prior: Cleanet (Zenodo 15726118, CC-BY) 'HD PBMC.fcs' unmixed markers; live (Viability low) CD45+ events; lymphocytes = CD3+ or CD19+ or
CD56+ (gates on the unmixed values, thresholds = minimum of the bimodal density, fixed by a written rule before looking at BSCCM).
Within lymphocytes, asinh(x/150) per marker, z-scored; ridge (alpha 1) z(HLA-DR) ~ z(CD19) + z(CD3) + z(CD56) + z(CD45) + z(CD14) + z(CD123)
and likewise z(CD19) ~ others (CD16 absent in Cleanet: not used). Coefficients frozen and written to results before BSCCM is touched.
Application: E14 predictions per direction; cells of the predicted lymphocyte gate (the N116/N119 gate: n116_gate.py); per target z-scoring of
E14 heads over the evaluated predicted-lymph cells (affine per target, no labels; disclosed as inference-time standardisation, cf. K048);
prior_t = ridge(other heads); final_t = E14_t + w (prior_t - z(E14_t)) * sd_t for t in (HLA-DR, CD19) inside the lymph gate, w = .5 fixed a priori;
other cells / targets unchanged.
PRIMARY: GOAL(E14 + prior) > .7087 (best .70325 + 2 x .0027). Mechanism gate (must hold for any adoption): within-lymph r of HLA-DR higher
than E14 in BOTH directions. Kill: GOAL <= .70325 OR within-lymph HLA-DR lower than E14 in either direction.
Secondary: w in (.25, 1) descriptive only; CD19 within-lymph r; S-BIAD452-fitted prior for CD19 (no HLA-DR there); Cleanet in-sample R^2.
Compute: CPU only. Expected: +.002-.005 GOAL (K049 oracle: within-lymph r .5 -> +.01 on E8), likely below the bar; the mechanism gate is the
main information.

## Changes
DEVIATION (2026-12-09, before ANY BSCCM data were touched by N127; decided on Cleanet only): the pre-registered gate rule 'minimum of the
bimodal density' was mis-implemented (200-bin valley between the two highest modes picked the noise tail: CD19 threshold -.03 -> 'lymph' gate
contained monocytes, r(HLA-DR, CD14) .30). Replaced by: valley between the main mode and the highest mode >= 1.5 asinh units ABOVE it with
>= 5 % of its density (else the highest mode >= 1.5 below), bin .25 on [p0.5, p99.5]; monocytes (CD14 above its valley) excluded from lymph.
Resulting gate (prior_coef.json): live 444,750, CD45+ 357,647, mono 96,103, lymph 238,133 (T .62, B .19, NK .20); thresholds CD3 4.95,
CD19 7.19, CD56 5.82, CD14 6.01. Prior: HLA-DR ~ others R^2 .42 (r with CD19 .60), CD19 ~ others R^2 .40. Script BSCCM_prior_cc.py fit.
NOTE 2026-12-09 (after this pre-registration): GOAL re-based by the user to min-over-8-markers r >= .80 from a shared LF latent (GOAL.md; E14 baseline .376 = CD19). The pre-registered PRIMARY above stays the verdict rule; the new metric (min/mean/count >= .8 per marker) is reported and used as the effect.sh value.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

RUN (CPU, 2026-12-09): `python3 -I BSCCM_prior_cc.py fit` (prior_coef.json) then `apply` (results/N127-external-marker-co-expression-prior-in-m/n127_scores.csv, n127_within_lymph.csv).
PRIMARY: GOAL(E14 + prior w.5) .70198 (b10 .71430 / b01 .68966) vs bar .7087 and E14 .70325 -> KILL (<= E14). Mechanism gate PASSED:
within-lymph HLA-DR r b10 .257 -> .309, b01 .175 -> .329 (first routing gain in BOTH directions; N120 lost b10 .24 -> .15); w 1.0 .365 / .508
(descriptive). Cost: within-lymph CD19 b01 .495 -> .423 (CD19 imputed from the weaker HLA-DR head) and b01 GOAL -.004.
POST HOC (descriptive, results/N127-external-marker-co-expression-prior-in-m/n127_permarker_posthoc.csv, new GOAL metric, mean of directions): HLA-DR overall r .491 -> .510 (pre-reg) / .510
(HLA-DR-only w.5) / .522 (HLA-DR-only w1); CD19 .376 -> .342 (pre-reg) / .376 (HLA-DR-only); min8 .376 -> .342 (pre-reg); mean8 .672 -> .676.

## Outcome
<!-- on close: bin/effect.sh N127 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
KILL on the pre-registered rule (GOAL .70198 <= E14). Finding: a co-expression prior learned ONLY on external jointly measured cells
(Cleanet PBMC, 26-marker spectral flow) transfers to BSCCM in both draws and routes B-cell identity into HLA-DR (+.05/+.15 within lymph),
unlike BSCCM-fitted routing (N114/N120). The bidirectional CD19 <-> HLA-DR coupling hurts CD19. Next: HLA-DR-only prior inside a joint
shared-latent decoder (pre-register; candidate for the new per-marker goal).
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N127 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
Plot: .agent-research/plots/per-marker-r_2026-12-09_0907.png (data: n127_plot.csv; per-marker r, markers paired)
Plot: .agent-research/plots/ (data: n127_plot.csv; per-marker r, markers paired)
Plot: .agent-research/plots/ (data: n127_plot.csv; per-marker r, markers paired)
<!-- files in .agent-research/results/N127-slug/ + external absolute paths -->

## Next
