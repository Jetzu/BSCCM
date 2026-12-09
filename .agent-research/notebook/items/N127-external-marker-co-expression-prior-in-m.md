# N127 · External marker co-expression prior in marker space: Cleanet 26-marker + S-BIAD452 learned E[target / other heads] applied to E14 outputs (HLA-DR/CD19 routing)

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: module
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
NOTE 2026-12-09 (after this pre-registration): GOAL re-based by the user to min-over-8-markers r >= .80 from a shared LF latent (GOAL.md; E14 baseline .376 = CD19). The pre-registered PRIMARY above stays the verdict rule; the new metric (min/mean/count >= .8 per marker) is reported and used as the effect.sh value.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N127 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N127 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N127-slug/ + external absolute paths -->

## Next
