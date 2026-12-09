# N133 Declined and Refuted Directions (checked 2026-12-09)

## Hard user constraints (never violate)
- **Inductive only:** no held-out test-draw labels OR images in training or SSL pretraining (K030, GOAL.md).
- **No hand-coded lineage-exclusivity priors or diagnostic rules:** learned priors from external jointly measured datasets are allowed; hard-coded rules are forbidden.
- **Clean labels, not inputs:** inputs keep real imaging artefacts; no slide-position/metadata inputs (RULES.md [permanent]).
- **K048 caveat:** do not extend inference-time test-slide background calibration beyond N005's existing per-slide empty-background scaling (open user ruling).

## Refuted / closed approaches (KNOWLEDGE.md K001–K059, R001–R006)
1. **Narrow marker-AE bottleneck replacing the image feature space (N131, K057):** 32-d masked marker AE latent destroys every marker (mean8 .526 vs .661; CD19 .07, CD123 .24).
2. **Per-slide source-decomposed heads/FiLM on BSCCM (N128, K058):** each single marker is labelled on exactly 1 slide per draw, so slide = marker panel; per-slide delta/FiLM absorbs the marker and test mean-FiLM collapses CD19 (.455 -> .017).
3. **Bidirectional / multi-target linear Cleanet co-expression supervision onto CD19 and CD56 (N127 K055, N132 K059):** pulling CD19 toward HLA-DR (N127) or toward Cleanet linear CD19~others (+0.25*CD123 + 0.19*CD14, N132) collapses CD19 (.384 -> .139-.165) and CD56 (.517 -> .327-.369).
4. **Adding Cleanet A8 bone-marrow (HD BM 1/2) LF+marker supervision to BSCCM (N132 Arm D, K059):** drops CD123 (.641 -> .570) and mean8 (.661 -> .648), likely due to bone-marrow myeloid progenitor mismatch + low-res 65x104 scatter crops.
5. **Composite `tpfov` (two-part + fov-re) and Cytoland members for the single-marker `min8` goal (N060-N065 K042, N132 diagnostic):** `tpfov` and `cytoland` drop CD19 by -0.10 to -0.12 vs paired `plain` MSE ConvNeXt members (`Plain-5` min8 .4195 vs `E14-wcls0` .3908).
6. **Single-draw loss/robustness tweaks on the same training signal:** RNC (N119), DSU (N115), lineage-specialist cascade (N116), source-OOF ridge stacking (N114/N120), AdaBN (N026), DANN (K018), CLIP/BLEEP under patient shift (N125 lit), tight-aperture labels (N118/N121 K050), consensus/separated local-bg labels (N067/N075), dense fluorescence crop auxiliary (N074), Wright morphology auxiliary (N101), DINO SSL (N091).
7. **Draw-0 gate loss (`w_cls > 0`) on `b01` (N117, N130 K056):** hurts cross-draw transfer (-.0076 b01 GOAL, 11/14 members); always use `--w-cls 0` for `b01`.
