# N102 look-back: 5 flat attempts since review N095 (record GOAL .6967, N085 E8; target .70; noise .0027; improved > .7021)

| item | scale | what changed | value | vs noise |
|---|---|---|---|---|
| N096 | module | correlation-matching loss on decoded markers (frozen-feature decoders; sandbox trainer) | probe GOAL .6414 vs .6647; sandbox co-expr .214 (bar .21) | worse |
| N098 | module | lineage classification heads (per marker / multiclass / on all 8 E8 members) | E8 heads T-vs-B .793 vs .821 | flat (secondary metric) |
| N099 | knob | E8-teacher noisy student (dense pseudo-labels, v10) as 9th member | E8+student .6966 (student alone .6816 vs control .6730, +.0086 both directions) | flat |
| N100 | module | field-balanced supervision (equal loss per (slide,FOV) per target) | .6676 vs control .6730 | worse (CD19/CD123 -.03..-.05) |
| N101 | paradigm | Wright-morphology auxiliary (step 1 passed: LF predicts same-cell Wright morphology r .51-.86) | .6657 vs .6730 (b01 +.0048 rare markers up, b10 -.0193) | worse |

Context from review N095: b10 .7066 already > .70, deficit = b01 (.6869); slide offsets/censoring refuted as ceiling (oracles .6971-.7020);
b01 trains on half the rows; rep0 within-slide label artefact caps grp:CD45 (.579 vs .884); FOV-bootstrap SD of GOAL .0092 (.70 inside noise).

**All 5 attempts assumed that a new training signal or output structure learned from the same two blood draws can move the
8-member ensemble beyond .6967 - but the one clear single-model gain (N099 student +.0086) is a distillation of that ensemble and
vanishes inside it, i.e. the ensemble already sits at what these two draws' labels support.**
