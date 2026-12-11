# N141 Diagnosis: Dual Bottleneck Breakdown — `min8 >= 0.80` Alignment & 6-Lineage Classification (2026-12-11)

## 1. Where Each Target Sits Today (Verified on Disk)
Sources: `N130` (`n130_per_marker.csv`), `N126` (`BSCCM_per_marker_ceiling_cc.csv`), `N137` (`BSCCM_n137_seeds.csv`), `N140` (`BSCCM_n140_scores.csv`).

| Endpoint | Current Best (Method) | Null Ceiling (N126) | Gap Diagnosis |
| --- | --- | --- | --- |
| `CD19` (`min8` bottleneck) | `.4195` (`Plain-5`), `.4280` (`ctrl_ens3`), `.436` (`N128 L+IFC`) | `.749` (cons. `.42`) | FOV-level background noise (`fovVarShare y=.61/.47`) caps raw `CD19 < .80` unconditionally (`K054`), while single-model sparse 1-of-8 MSE loses within-FOV B-vs-T signal (`wf r=.57`) and `N140` `0.5*AUC` loss on `reg` dropped `CD19` to `.372` |
| `HLA-DR` | `.4978` (`E14-wcls0`), `.4815` (`n137a_ens3`), `.5273` (`N134 ens3`) | `.962` (cons. `.90`) | Model/routing-limited: `8–18%` of variance is within-Lymph (`N127` Cleanet prior `.365/.508`), `66–70%` is Gran+Mono; regularized `N137-A` eliminated ep 6->10 overfitting (`+.0157`) |
| `CD56` | `.5460` (`E14-wcls0`), `.5380` (`n137a_ens3`), `.5469` (`n140a_s0`) | `.763` (cons. `.13-.24`) | Label-capped `< .80` (`K054`), but `N137-A` (`+.0170`) and `N140-A` (`+.009` over `n137a`) show genuine NK feature headroom (`NK recall .65 -> .764`) |
| `CD123` | `.6452` (`E14-wcls0`), `.6461` (`n137a_s0`), `.6611 b01` (`N129 mc200`) | `.980` | Ultra-rare (~1–2% Baso/pDC); strongly encoder-limited (`B200->B400 +.047`, `N129 mc200` b01 `.661`, `Baso recall .367 -> .525` in `N140`) |
| `CD45` / `CD3` | `.785 / .802` (`Plain-5+n134+n136 CD3 .8018`) | `.999 / .984` | `CD3` crosses `.80`; `CD45` sits `.015` below `.80` (`n137a +.0086 -> .778`) |
| **6-Lineage `pair_mean`** | **`.9212` (`n140a_ens3 [lin]`, `s2 .9251`)** vs `.9090` (`n137a`) | `—` | **Massive win, incomplete calibration**: pairwise separation is near ceiling (`>.92`, `Neutro vs Baso .903`, `NK vs Baso .971`), and `slide_ctrl` dropped to `.0370`, YET **`bal_acc6` is only `.6623` (`[lin] .6535`)!** |

## 2. Why `bal_acc6 = 0.662` Lagged Behind `pair_mean = 0.921` in N140 (Mathematical Root Cause)
1. **Unidentifiable 1-vs-Rest Calibration Under Partial 1-of-6 Supervision:**
   BSCCM single-antibody slides observe ONLY `Y_k in {0, 1}` for ONE lineage `k`. A cell negative on slide `k` (`Y_k = 0`) is NOT merely "negative for class `k`"; it specifically belongs to **one of the 5 complementary lineages `c != k`** (`P(c != k | x) = 1 - q_k(x)` on a 6-way softmax)!
   In `N140`, 6 independent binary focal logits were trained with `pos_weight <= 20` on `~90%` negatives and normalized only post-hoc by per-class `z`-scores at test time. This inflated `Baso/pDC` (`recall .525`) while tanking `Neutro` (`recall .755` vs `.825`) and `T` (`recall .581` vs `.654`).
2. **Exact Complementary-Label Marginal Likelihood Is Closed-Form and Strictly Proper:**
   For a 6-class softmax probability vector `q = softmax(z_1..6)`:
   - Positive on slide `k` (`Y_k = 1`): observed class `y = k`, loss `-log(q_k)`.
   - Negative on slide `k` (`Y_k = 0`): exact marginal likelihood of the complementary event `y in {1..6} \ {k}` is `P(Y != k | x) = 1 - q_k = sum_{j != k} q_j`, loss `-log(1 - q_k)`!
   Ishida et al. (NeurIPS 2017) / Chou et al. guarantee that under mild overlap across mutually-exclusive classes, minimizing `-w_pos*log(q_k) - w_neg*log(1 - q_k)` on shared softmax logits recovers the **true calibrated Bayes posterior `q_c(x) = P(C=c | x)`**, allowing Bayes-optimal imbalanced decoding `argmax_c (q_c(x) / pi_c^alpha)`.
3. **Why `reg` Was Hurt in N140 (`min8 .372 vs .407`):**
   Minibatches of 256 average `<1–2` `CD19+` cells per step; adding `0.5 * L_auc` onto continuous `reg` heads forced `CD19` logits into binary step-rank noise (`own_B .842 -> .785`). Decoupling (`lin_reg_auc_mult = 0.0`) preserves `reg` completely while keeping `>= .92` pairwise + calibrated softmax in the shared representation.
4. **Why Single Models Trail E14-wcls0 on Continuous Alignment (`mean8 .664 vs .677`):**
   Every BSCCM cell carries only 1/8 regression labels (`N133`), and the 14 diverse architectures/views inside `E14-wcls0` share residual variance reduction that NO sparse single-stain loss has ever distilled into `ConvNeXt-B400` / `N129` encoders (`N040/N099` used `ResNet50` on `v5`).

## 3. Falsifiers
- **F1 (N142 Complementary Softmax vs N140 1-vs-Rest Focal + Bayes Decoding):** If training shared 6-way softmax logits with exact complementary-label NLL `-log q_k / -log(1 - q_k)` + source-prior `q_c / pi_c` decoding (with `lin_reg_auc_mult = 0.0`) fails to beat `N140` (`bal_acc6 0.6623`, `pair_mean 0.9212`, `min8 0.3721`) while keeping `slide_ctrl <= 0.042`, then 6-lineage accuracy is limited by irreducible LF ambiguity rather than 1-vs-rest miscalibration.
- **F2 (N143 Dense Multi-Teacher Distillation into Single N137-A / N129 Encoder):** If distilling dense 13-target source-draw ensemble predictions from `E14-wcls0` (+ `N140` ensemble lineage predictions) into ONE regularized `ConvNeXt-B400` / `N129` student fails to beat both `n137a_ens3` (`mean8 0.6701, GOAL 0.6990`) and `ctrl_b400_3s` (`min8 0.4280`) across 3 seeds, then single-encoder capacity rather than 1-of-8 label sparsity bounds alignment.
- **F3 (Goal Reachability / Re-scoping Check):** On v10 labels, `CD19` (`r_max <= .749`) and `CD56` (`r_max <= .763`) are bounded `< .80` by FOV background error (`K054`). Re-evaluating alignment via (a) calibrated 6-lineage classification (`bal_acc6`, `pair_mean`), (b) external jointly-measured `S-BIAD452`/`Cleanet` 9-to-26 marker benchmarks, and (c) model-limited BSCCM markers (`HLA-DR`, `CD123`, `CD45`, `CD3`) distinguishes genuine model/representation gains from v10 label noise.
