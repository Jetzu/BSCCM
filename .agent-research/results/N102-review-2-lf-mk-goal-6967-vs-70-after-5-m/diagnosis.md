# N102 diagnosis (Claude)
Bottleneck hypothesis: ENSEMBLE SATURATION UNDER A FIXED TWO-DRAW LABEL SET. Gains that come from better use of the same labels
(distillation N099, structure N096/N098, reweighting N100, auxiliary signal N101) either move single models toward the ensemble
(N099 student .6816 -> E8+student .6966 = E8) or trade targets against each other (N100, N101: rare markers up in one direction,
others down). The remaining deficit is b01 (.6869) and is dominated by draw-1 test labels (rep0 grp:CD45) and b01 source coverage;
the target gap (.0033) is smaller than the test-set SD (.0092), so GOAL cannot resolve the effects these methods can buy (~.002-.005).
Evidence: N094 (seed averaging +.0006), N091 (DINO member -.0016), N099 (+.0086 single -> -.0001 ensemble), N095 oracles (per-slide
affine .6996), bootstrap SD .0092. Falsifier: an ensemble member trained on a genuinely different signal (other data, other label
source) that adds >= +.005 to E8; or a held-out third draw where E8 scores differently from .6967 by more than the bootstrap SD.
