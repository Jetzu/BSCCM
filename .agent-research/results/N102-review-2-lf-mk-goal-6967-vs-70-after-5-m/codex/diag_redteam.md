# The tested ninth members add little. Two draws do not establish a ceiling.

**Verdict.** E8 scores **.69673**, below the fixed .700 target. The data resolve how little the N099 student adds to this ensemble. They leave open how well a different predictor could score and how E8 would perform on a new isolation. A simpler explanation fits the stall. The student learns E8's predictions, the other two new regressors trade gains across targets, and a few fields exert substantial leverage on the absolute score. [Claim under review](../diagnosis.md#L2) · [Registered endpoint and noise source](../../../notebook/GOAL.md#L3)

## What the saved predictions show

I rebuilt the eight members, including both seed averages and the pooled-column substitutions. All component and candidate files had identical ordered, unique cell IDs within direction. The original masks gave 13,113 evaluation rows for b10 and 26,322 for b01. Each “+” row uses one ninth of the candidate and eight ninths of E8 before computing the 11 correlations. N100 and N101 additions are retrospective. Inputs were `runs/<member>_<direction>/eval_preds.npz` and `targets_v5cx_v10.npz` under `/hnvme/workspace/v181bb10-bsccm/`. [Member and score definitions](../../N085-stronger-members-convnext-s-with-120-ep/n085_score.py#L12) · [Archived student control](../../../notebook/items/N099-e8-teacher-noisy-student-on-v10-dense-ps.md#L24)

| Predictor | b10 | b01 | GOAL | Paired 95% field interval for GOAL change vs E8 |
|---|---:|---:|---:|---:|
| E8 | .70657 | .68689 | .69673 | — |
| + N051 control | .70666 | .68616 | .69641 | — |
| + N099 student | .70687 | .68643 | .69665 | [−.00076, +.00059] |
| + N100 field-balanced | .70662 | .68602 | .69632 | [−.00105, +.00024] |
| + N101 morphology | .70552 | .68723 | .69638 | [−.00143, +.00103] |

**N101's b01 gain transfers mainly on CD19.** Against the single-model control, morphology gained .00476 in b01. Against E8, the ninth member gained **.00034** there (paired interval −.00123 to +.00184). Relative to adding N051 at the same weight, adding N101 gained .00108 in b01. Against E8 alone, CD19 gained .00780, CD123 only .00047, and pooled CD45 lost .00147. In b10 the net change was −.00105. Selecting just the favorable direction or marker after inspection would require independent confirmation. [Single-model per-target results](../../N101-wright-morphology-auxiliary-for-the-lf-e/n101_scores.csv#L2)

**The student shares more of E8's errors than its control does.** For each member pair I correlated the signed raw errors, prediction minus measured v10, within each target and averaged the 11 correlations. Ranges below span member pairs after that averaging.

| Residual correlation | b10 | b01 |
|---|---:|---:|
| Among E8's 28 distinct pairs | .902 (.867–.945) | .939 (.920–.967) |
| Student vs eight members | .926 (.895–.975) | .952 (.927–.994) |
| Student vs E8 mean | .969 | .978 |
| N051 control vs E8 mean | .948 | .972 |
| N101 vs E8 mean | .926 | .961 |

Shared label error enters both residuals. In fact, E8 member **prediction** correlations average .909 in b10 and .898 in b01, reversing the direction ordering of residual correlations. High residual agreement identifies neither the source of the error nor a lack of biological signal. The student improved on its control by .00861 (paired field interval +.00463 to +.01260) while bringing its predictions closer to E8. [Student training objective](../../../notebook/items/N099-e8-teacher-noisy-student-on-v10-dense-ps.md#L10)

## Where the diagnosis overreaches

**Absolute-score noise and paired-change noise answer different questions.** I resampled whole (slide, FOV) groups with replacement within each slide, keeping its field count fixed, using independent draws and identical weights for every model on each resample (2,000 replicates, NumPy seed 102). Recomputing masked Pearson correlations gave E8 an SD of .00902 and a percentile interval of [.67695, .71178], consistent with N095's .0092. The SD for **E8+student minus E8 was .00036**. A .0033 absolute gap is uncertain over field sampling, yet a .0033 improvement from this particular addition is well outside its paired interval. Both intervals condition on trained predictors and the two observed isolations. The .0027 seed SD and the >.7021 improvement rule serve separate purposes. [N095 resampling code](../../N095-review-lf-mk-common-11-goal-6967-vs-70-a/agents/ab_data/ana11.py#L5) · [Decision rule](../attempts.md#L1)

**The sampling uncertainty has identifiable leverage.** Dropping draw-0 CD123 field (slide 7, FOV 2964, six cells) changes b10 CD123 by +.0940 and the two-direction GOAL by +.00427. Dropping draw-1 CD19 field (slide 6, FOV 22118, eleven cells) moves GOAL by −.00336. The five largest absolute field deletions account for 80% and 62% of the sum of squared direction-score changes, respectively. Both fields belong in the official score. Their influence explains why sampling alone can straddle .70 without assigning errors to rep0. [Earlier bright-tail variance audit](../../N059-review-3-lf-mk-v10-goal-6862-target-70-a/diagnosis.md#L39)

**Five attempts do not supply five independent ensemble tests.** N096 used a decoder probe and sandbox, N098 tested lineage AUROC, and only N099 registered the E8 addition. N082's matched-step increase in source rows raised b01 by .0178 on an unchanged destination. This supports source coverage as a competing explanation. Rep0 and rep1 have different cells. A low within-slide correlation and background-model disagreement cannot quantify irreducible label error. Likewise a different E8 score on a third draw would establish variation across draws while leaving the attainable optimum on the original two unknown. [Attempt endpoints](../attempts.md#L5) · [Coverage control](../../N082-step-matched-learning-curve-50-training/goal_summary.csv#L2) · [Measurement identifiability](../../../notebook/items/N064-noise-ceiling-bracket-for-the-v10-goal-p.md#L32)

**Even an oracle needs a control.** Nonnegative least squares with an intercept, fitted separately per target and direction to the eight E8 predictions using destination labels, reaches .70874 in-sample. Holding out one of five disjoint field folds per slide and scoring the assembled predictions yields .69547 (one seeded partition). Optimistic weight selection can manufacture a threshold crossing. Neither diagnostic supplies an inductive improvement. Six E8 members had already been selected on these draws. No training-seed replication, independent same-cell reference assay or untouched isolation was available for this audit. [Selection history](../../../../README.md#L6)
