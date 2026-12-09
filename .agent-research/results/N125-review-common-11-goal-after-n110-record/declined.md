# Declined / refuted directions (checked: MEMORY.md, HANDOFF_2026-12-08.md constraints, KNOWLEDGE ## Refuted, user messages 2026-12-09)
User/handoff constraints (hard):
- Inductive only: NO test-draw data in training (labels or images; SSL excludes the held-out draw). Test-slide background calibration (K048) = open ruling, not extended.
- No hand-coded lineage-exclusivity priors and no diagnosis-type metrics; LEARNED priors from external jointly-measured data are allowed.
- Clean labels, not inputs (no input denoising/cleaning as a lever).
- User 2026-12-09: "focus on finding an optimal alignment of markers and labelfree images ... you may use all available datasets" (external data ALLOWED).
- Never commit to main / merge; checkpoints weights-only to HF; never upload data.
Refuted / exhausted (KNOWLEDGE + items):
- Shared-trunk two-stem training with ImageStream S-BIAD452 (N081: GOAL -.0057, no transfer).
- Decoder capacity / rank-k / kNN / AE priors on frozen features (N087 flat); feature-preserving FT, LP-FT (N090 worse); DINO SSL (N091 flat).
- Label-side registration / tight-aperture labels (N118, N121 FAIL QC).
- Model-side readout / loss / robustness: stacked readouts (N114, N120), DSU (N115), lineage specialists (N116), RNC (N119).
- Unsupervised domain alignment (DANN, CORAL, OT, Macenko) for GS / clinical transfer (N010/N011/N020/N056).
- Ensemble widening with more of the same member types saturates (K039, N094).
