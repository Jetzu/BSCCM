# N102 diagnosis (Claude)
Bottleneck hypothesis: ENSEMBLE SATURATION UNDER A FIXED TWO-DRAW LABEL SET. Gains that come from better use of the same labels
(distillation N099, structure N096/N098, reweighting N100, auxiliary signal N101) either move single models toward the ensemble
(N099 student .6816 -> E8+student .6966 = E8) or trade targets against each other (N100, N101: rare markers up in one direction,
others down). The remaining deficit is b01 (.6869) and is dominated by draw-1 test labels (rep0 grp:CD45) and b01 source coverage;
the target gap (.0033) is smaller than the test-set SD (.0092), so GOAL cannot resolve the effects these methods can buy (~.002-.005).
Evidence: N094 (seed averaging +.0006), N091 (DINO member -.0016), N099 (+.0086 single -> -.0001 ensemble), N095 oracles (per-slide
affine .6996), bootstrap SD .0092. Falsifier: an ensemble member trained on a genuinely different signal (other data, other label
source) that adds >= +.005 to E8; or a held-out third draw where E8 scores differently from .6967 by more than the bootstrap SD.

## Revision after the agents (codex/diag_redteam.md, agents/assumption_breaker.md, agents/lit_saturation.md, agents/outsider.md)
- Ninth members from E8's own signal change GOAL by <= +-.0015 with paired field-bootstrap SD .00036: precisely zero, not unresolved.
- Ensemble-size scaling over all 255 subsets of E8: a 1/k fit gives .7000 (< .7021) but a 1/sqrt(k)+1/k fit of the same 8 means gives
  .7032 (gate b430310db0b03b1e XF4): the same-family asymptote is NOT identified by these data.
- The remaining deficit is a bias shared by every member, concentrated in CD19, HLA-DR, CD56 (leave-one-target-out .7303/.7180/.7127).
- Cross-direction weighting adds <= +.0006; in-sample weighting .7087 does not transfer.
- Absolute GOAL SD .009 (single fields move it by up to +-.004); paired changes are resolvable (power ~.87 for +.004 at rho .99).
Revised bottleneck: a shared bias on 3 dim lymphocyte markers. Ninth members built from E8's own signal do not move the GOAL (measured;
their effect on CD19/HLA-DR/CD56 alone was not measured separately);
whether more same-family members could reach .7021 is NOT identified (asymptote .7000 vs .7032 depending on the fit, gate XF2/XF4).
New information sources (encoder scale / input views / more draws) or label changes are the better-supported bets, not the only ones.
