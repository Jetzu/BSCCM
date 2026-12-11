# N141 Declined and Refuted Directions (checked 2026-12-11)

## Hard user constraints (never violate)
- **Inductive only:** no held-out test-draw labels OR test-draw images in training, SSL pretraining, thresholding, priors, or gates (K030, GOAL.md).
- **No hand-coded lineage-exclusivity priors or diagnostic rules:** learned priors from external jointly measured datasets are allowed; hard-coded rules are forbidden.
- **Clean labels, not inputs:** inputs keep real imaging artefacts; no slide-position/metadata inputs (RULES.md [permanent]).
- **K048 caveat:** do not extend inference-time test-slide background calibration beyond N005's existing per-slide empty-background scaling (open user ruling).

## Refuted / closed directions (KNOWLEDGE.md K001–K065, R001–R006)
1. **FOVBatchSampler / within-FOV cosine GAR (N134 K062, N137 Arm B K064):** Grouping minibatches by FOV drops rare-positive `CD123` by `-0.087` to `-0.093` even without cosine loss; cosine normalization amplifies empty-FOV noise (`CD19 -.045`). Retired.
2. **Large-radius cross-slide FFT style mixing (`rad=12`) + Horvitz-Thompson tail batching (N136 K063):** `rad=12` mixes cell-body wavelengths (>=10.7 px) and drops single-model `CD123 -.076`, `mean8 -.021`.
3. **Heteroscedastic Bayesian posterior-mean mixture decoding on shrunk LF predictions (N135 K061):** Double-shrinks already-regressed `E[y|x]` predictions and misses Cleanet granulocytes, hurting even same-draw OOF (`mean8 .6861 vs .6914`) and test `min8` (`0.3407 vs 0.3908`).
4. **Adding pairwise lineage AUROC / ranking losses directly onto continuous `reg` heads (N140 K065):** Minibatches of 256 have `~0–2` `CD19+` cells; pushing `reg` with pairwise ranking hurts sparse `CD19`/`B` (`min8 0.3721 vs 0.4072`, `own_B 0.785 vs 0.842`). Keep ranking/classification losses off the continuous `reg` head.
5. **Narrow marker-AE bottleneck replacing the image feature space (N131 K057):** 32-d masked marker AE collapses every marker (`mean8 .526 vs .661`, `CD19 .07`, `CD123 .24`).
6. **Per-slide source-decomposed heads/FiLM on BSCCM (N128 K058):** 1 slide = 1 marker panel per draw, so slide deltas absorb marker signal (`b01 CD19 .455 -> .017`).
7. **Symmetric Cleanet linear co-expression supervision onto `CD19`/`CD56` + Cleanet A8 BM (N127 K055, N132 K059):** Collapses `CD19` (`.139-.165`) and `CD56` (`.327-.369`); Cleanet BM hurts `CD123` (`.641 -> .570`).
8. **Draw-0 gate loss (`w_cls > 0`) on `b01` (N117, N130 K056):** Hurts `b01` transfer (`-.0076` GOAL). Always `--w-cls 0` on `b01`.
9. **Composite `tpfov` / `cytoland` members for single-marker `min8` (N132, N133):** Drag `CD19` down by `-0.10` to `-0.12` relative to plain MSE ConvNeXt members (`Plain-5` `min8 .420` vs `E14-wcls0 .391`).
10. **Single-draw nuisance tweaks already falsified:** RNC (N119), DSU (N115), lineage-specialist cascade (N116), source-OOF ridge stacking (N114/N120), AdaBN (N026), DANN (K018), CLIP/BLEEP (N125 lit), tight-aperture labels (N118/N121 K050).
