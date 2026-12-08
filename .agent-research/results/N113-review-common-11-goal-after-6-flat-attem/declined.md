# Declined / refuted directions (MEMORY feedback + KNOWLEDGE Refuted + user rulings), BSCCM, as of 2026-12-08
- INDUCTIVE ONLY: no held-out-draw data in training, SSL must EXCLUDE the held-out batch; no transductive tricks (test-time
  adaptation on test images, test-set pseudo-labels, test-draw statistics beyond the per-slide empty-background flat-field
  calibration already in N005 normalisation (K048, user ruling on that still pending)).
- No hand-coded lineage/exclusivity rules (user 11-17); a LEARNED co-expression prior from external joint data is OK (11-24).
- No diagnosis/clinical metric as the goal. Labels: clean LABELS only; inputs keep their artefacts (augment instead); position carries
  no biology (11-09). Per-marker label scale fixed by the v10 rule; label re-definitions need user OK and are a re-base, not progress.
- Zero-shot single-draw prediction counts; no best-of-K / verifier selection on test (user 10-12, general).
- No Modal; GPU > 25 GPU-h needs approval (user 12-04: "as much compute as you need" -> treated as approval); preempt queue.
- Distillation is a last resort (user 10-12, general); memorisation unacceptable.
- Refuted/flat already (do not repeat): stain normalisation/DANN; Procrustes alignment; unanchored cross-slide students; more members
  of the same families (N055, N091, N094, N111/N112: L plain seeds/weights); seed averaging (N094); decoders on frozen features (N087);
  feature-preserving fine-tuning (N090); ViT/DINOv3/DinoBloom encoders (N053); flow-matching decoders (N034, N044, N087); unsupervised
  domain alignment for clinical smears (N056); FOV shortcut (N092); per-cell background labels v8 (failed QC); correlation matching on
  means (N096); lineage heads (N098); field balancing (N100); morphology aux (N101); E8-distilled students as members (N099);
  input-view (channel-subset) members (N104); dropping rep0 pooled training labels (N105); ImageStream co-training via a shared
  trunk (N081); head/loss family (N060-N065: twopart, pair-diff, per-FOV offset, pearson, HL-Gauss, panel) as GOAL movers.
