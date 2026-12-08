# N113 diagnosis (Claude)
Gap: target .70 is already met by the point estimate (E12 .7008; all 19 current members .7017), but not by the GOAL.md acceptance
rule (best .6967 + 2 x seed noise = .7021). All 19 vs E8: +.0050 point (bootstrap mean .0053), paired field bootstrap 95 % [+.0011, +.0096] (n113_boot_all19_vs_E8.csv),
i.e. resolvable as a paired change, .0004 short of the absolute bar (.70169 vs .7021). So the immediate obstacle is partly the decision rule.

Bottleneck hypothesis: a SHARED BIAS under the draw shift on dim lymphocyte/DC markers, not member variance. Per target (all19,
n113_per_target.csv): CD19 .41/.39 (b01/b10), HLA-DR .45/.52, CD56 .58/.49, CD123 .63/.61, grp:CD45 b01 .66 vs b10 .78; the other six
are .73-.92. Moving from E8 to 19 members changed these by <= +.05 (CD19) and ~0 elsewhere. Literal parity (b01 r = b10 r per target) gives .7096;
closing only the targets where b01 < b10 (keeping b01 where it is better) gives .7195 - a one-sided oracle (red-team M1); the b01 shortfall
sits mostly in grp:CD45 .12, grp:CD16 .09, HLA-DR .08, CD3 .05.
Evidence: (1) N106 both-draw reference b01 .7188 vs inductive .6869 (+.032; HLA-DR +.13, grp:CD45 +.05): the b01 error is
learnable WITH draw-1 data (confounded by volume/image exposure; N109 equal-budget mixture +.015 single). (2) K028/K043: test
labels carry FOV-level background-model error (within-FOV scoring .72; rep0 vs rep1 grp:CD45 .58 vs .88 inside the b01 test draw):
part of the "bias" is test-label error no model can remove. (3) Same-family capacity/members saturate: N103 +.0026, N110 +.0015
over E10, N112 +.0005 over E12; ninth members from E8's own signal +-.0015 (N102).
Ceilings already measured: within-FOV .72 (label FOV error), in-distribution reference .7188 b01, rep0 label QC re-base .7068.
What would falsify it: an inductive change that moves CD19/HLA-DR/CD56/grp:CD45-b01 by >= +.03 each without new information
(then the bias was optimisation/capacity); or a third draw where all members' per-target ranks differ (then it is test-label error,
not shift).
Implication: progress needs either (a) a new information/invariance source aimed at the draw shift on these markers (training-side
augmentation that simulates draw-to-draw nuisance, external lymphocyte data, a different training signal), or (b) a ruling on the
decision rule / label QC (re-scope), because the rest of the metric is near its measurable ceiling.

## Revision after the agents (agents/codex_diag_redteam.md, assumption_breaker.md, lit_crossdonor.md, lit_neighbours.md, outsider.md)
- Red-team (High): a simpler explanation fits the attempts equally well - diminishing returns of highly correlated members (pairwise residual r
  median .90 b10 / .94 b01, range .86-.96, measured first-hand in n113_resid_corr.txt; the agents' '.95-.97' was too high) plus a record rule that classifies sub-.7021 gains as flat; CD19 alone carries ~70 % of the all-19 net gain. The data do not
  separate "draw-shift bias" from "limited LF signal + label error". Accepted: the bottleneck statement is narrowed to "error shared by
  all members", source unresolved. Reproduced first-hand: point .70169 - .69673 = +.00496; literal parity .7096 (n113_diag.py output).
- Assumption breaker (CPU, saved predictions; oracle fits use test labels = upper bounds): every single-marker target is ONE slide per
  draw (CD19 b01: 722 cells / 82 FOVs; per-target FOV-bootstrap SE up to .12); b01 grp:CD45 = rep1 .882 vs rep0 .580; source-free
  monotone recalibration +.002 at most; class-offset oracle +.008; HLA-DR is model error (within-FOV r .52/.49, inside predicted
  lymphocytes only .17/.15 = missing B-vs-T identity); CD19/CD56 error is mostly label FOV variance (CD19 between-FOV label share
  .61/.47 vs prediction .22/.14); a test-fitted cross-head ridge lifts HLA-DR .52->.61 / .45->.56 and grp:CD45 .78->.85 / .66->.70
  (ceiling ~+.016 GOAL; source-fitted share unknown; HLA-DR granulocyte bias flips sign between directions).
- Literature: no published cross-donor gain for label-free marker prediction; input-space (physics/stain) augmentation closes little
  across batches (our N041 +.0025; paired-view Cell Painting 8 % of the gap), feature-statistic perturbation (DSU/ABRA) is the one
  single-source DG family with large reported OOD gains (RxRx1-WILDS 28.7 -> 39.6; classification). Paired BCa-CI claims are the
  field's standard for small gains; no source supports an absolute best + 2 sd bar on a fixed test set. BSCCM paper: draw-1 'all'
  CD19 stain at 35 % antibody (label-side SNR) [to verify first-hand].
Revised bottleneck: (1) member-shared error, largest and model-side on HLA-DR (B/T identity) and grp:CD45-b01, label-side on CD19/CD56;
(2) the decision rule cannot resolve gains < .0054 even when the paired test does.
