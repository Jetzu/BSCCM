# TODO

## Next
- K006: head transfer was never re-tested on detrended autofl truth (only distillation, K011).
- K014: LF information map only on the FOV split; batch-held-out map not run.

## Unverified claims

## Unresolvable

## Parked by review N038 (results/N038-review-lf-mk-common-11-batch-held-out-go/ideas.md)
- E slide-replicate nuisance subspace (project between-slide directions out of frozen features), < .5 GPU-h.
- F correlation-direct / HL-Gauss / mixture head for weak markers (likely flat vs noisy eval labels).
- G photon summaries as auxiliary label-side targets (CD123/HLA-DR first), ~.8 GPU-h.
- H reconstructive SSL (masked LF detail / held-out LED prediction), 2-3.5 GPU-h; SSL encoders: check the hist_row<0 filter in train_ssl_lf.py row selection before reuse (Codex).
- I synthetic-aperture probe on the 4,304 batch-1 single-LED cells (hardware ceiling).
- K down-weight the dim batch-1 'all' replicate-0 slide for grp targets.

## Parked from review N059 (2026-11-18)
- Fluorescence spatial descriptors (membrane ring/core, within-cell quantiles) as privileged auxiliary targets (Codex idea 5; 2-3 d build).
- Split-half (pixel checkerboard) reliability of raw fluorescence through the v10 pipeline -> per-marker r_max ceiling (outsider M2; CPU hours).
- Learning curve 1/8..1 of the source draw, in-dist + cross-draw (outsider M3; 6-10 GPU-h) -- run if N062 suggests label starvation.
- Simulated readout randomisation hedge: CPU test on saved predictions first; GPU only if >= +.0054 (lit_crossbatch idea 3).
- Per-target ensemble weights / cross-target stacker fitted on source OOF predictions (outsider 4; cross-target part may be a declined lineage prior).
- USER DECISION: few-shot new-draw readout protocol (.7042 with >= 200-500 labelled new-draw cells per target; AB s3).
- Noise-ceiling bracket on GOAL cells (lit_noisy_ceiling idea 1): unstained-cell noise floor + pixel split-half (Spearman-Brown) + FOV residual variance; pre-registered: optimistic ceiling <= .72 -> report .70 as near-ceiling; CD19/CD56 ceilings >= .75 -> "label-limited" refuted.
- [done N059, killed] Neighbour-bleed test: mean partial r .023 (n059_neighbour.csv).

## Parked by review N066 (2026-11-19; results/N066-review-4-lf-mk-v10-goal-6862-target-70-a/ideas.md)
- AFTER N067 labels exist: one regression head per label version (v10 / local-bg; Wei et al. ICML 2023 separation > aggregation at high noise), 1 GPU-h.
- AFTER N067: precision-weighted targets from 3 background models via triple collocation (third = annulus/plane background); CPU check first.
- AFTER N067: residual correlation of v10- vs consensus-trained members on CD56/HLA-DR/grp (<= .90 -> label-diverse ensemble), 0 GPU-h.
- Rescore frozen members on held-out-draw splits 0+1 (10x cells; GOAL-level FOV-bootstrap SD .0089 vs seed noise .0027) -> needs an eval-only mode in train_lf.py; .5 GPU-h. Diagnostic of split-2 selection bias.
- b01 recipe audit: class losses and the binary grp:CD123/HLA-DR/CD14 target are active only when training on draw 0 -> arms w_cls 0 / drop binary target (1.2 GPU-h).
- Morphology micro-cohort supervision (Codex N066 idea 3; needs LF embeddings of all training cells).
- Assay-conditioned forward model of the 6 raw fluorescence channels (Codex N066 idea 5; 3-5 d).
- Raw-space negative-population (dsb/ADTnorm-like) background correction of TRAINING labels (lit_labelnoise I3).
- FOV/cell reliability weights from background-model disagreement (Codex 2, lit I4): CPU check that disagreement predicts |residual| first.
- Extra pooled labels from single-antibody slides (full_model_unmixed on CD45/CD16 slides; assumption breaker I3; capped, single heads carry the info).

## Parked by review N079 (2026-11-23; results/N079-review-5-lf-mk-v10-goal-6862-target-70-a/ideas.md)
- Latent cell-state mixture model (outsider 2) -- only if N080 shows single-marker training loses joint structure.
- Marker-adapted ViT with physical 3-channel rendering + adapter (Codex 3 / outsider 1); N053 ViTs were worse.
- BSCCM-coherent 566-angle teacher distillation (Codex 5; draw 1 only -> b1to0 only); CPU ridge gate first.
- Hybrid handcrafted morphology bridge IFC<->BSCCM (Codex 6); CPU gate first.
- Leave-one-marker-out transfer test of the shared representation (lit D).
- Joint-correctness card on BSCCM 'all' cells (lit A): 4x4 pooled correlation matrix, within-gate r, gating F-score.
- OMIP-069 40-colour PBMC flow panel as a joint-distribution reference (N077 scout).
- Migrate figures/overview (fig1-fig18) to pfig.deliver (paper + slide folders, .md captions; user rules 2026-11-28); make_*.py still call pfig.save, which now refuses. Add N096 corr-loss arms to fig12/fig13 then (CSVs already contain them). (N097/N096, 2026-11-29)
- Down-weight rep0 pooled labels in b10 training (N095 #4, 1.5 GPU-h)
- Tobit/censored loss alone at 10 epochs (N095 #5)
- Source out-of-fold stacker: single outputs -> pooled residual (N095 #6; AB cross-direction stacker -.06)
- Field-randomised background views (N095 #7)
- Gradient-conflict projection for the gate head (N095 #8)
- Same-init weight soups of E8 members (N102 #5)
- Rare look-alike ranking pairs CD123/CD19 (N102 #6, codex)
- Per-cell stability ensemble weighting (N102 #7)
- Fluorescence-aperture mis-pairing audit (N102 #9)
- External multi-donor WBC dataset as third domain (N102 #12; verify availability first)
- Quantify the N005 input-normalisation caveat (gate XF1, 12-04): refit led_norm per-slide scale/s_c on source-draw cells only and re-score one member; per-slide background scaling uses test slides' own background pixels (no labels).
- N103 SSL wandb runs live in runs/n103_ssl_cnxb_200_ex*/wandb (not synced by the cron): wandb sync them from helma2 after the jobs end (gate XF4).
- [ ] N110 close block (gate 34dad8b0 XF1-XF3, rejected for launch, fix before scoring E14): n110_score.py copy check on labelled rows
      only, completeness = result.json present (written last by train_lf), member copy criterion = mean |r| over targets (not max).
- [ ] PR bsccm-work -> bsccm-data-model: gh not authenticated; PR text in logs/PR_bsccm-work.md (user opens + merges by hand).

## Parked by review N113 (2026-12-08; results/N113-review-common-11-goal-after-6-flat-attem/ideas.md)
- Early-layer invariance front-end (instance / local-contrast norm or augmentation-consistent stem) -- after N115 (same family, DSU first).
- C-Mixup label-distance mixup for the dim targets (~1 GPU-h).
- Auxiliary prediction of withheld high-angle darkfield energy from the other LEDs (Codex N113 idea 5; CD123 / lymphoid cues).
- USER: joint-labelled, optics-matched specimens or same-cell reacquisitions (Codex N113 ideas 2, 6); external co-expression prior ruling.
- USER RULINGS (review #3 without progress): paired field-bootstrap acceptance rule (all-19 vs E8 +.0050 [+.0011, +.0096]); replicate-QC
  scoring (b01 grp targets rep1 only .7138); noise-ceiling / within-FOV normalised score.
- Verified fact for KNOWLEDGE (BSCCM paper S1.5): draw-1 'all'-antibody slides used 35 % of the CD19 antibody amount; LED119 brightness
  differs between batches -> label-side SNR on the pooled CD3/CD19/CD56 group of draw 1.
- [done 2026-12-08, CPU] Gate XF1: source-only s_c differs from the stored both-draw s_c by <= 4.4 % per channel (N113 xf1/xf1_sc_by_draw.csv);
  negligible; re-training with source-only s_c only if the user rules the K048 per-slide calibration out.
- (N125 parked) Oracle without test slides: N106 rerun excluding the test slides' split-0 fields (~6 GPU-h) - does any both-draw gain survive? (redteam I1)
- (N125 parked) Generative inversion: conditional flow p(SSL emb | markers, slide code), infer markers with the slide code marginalised (outsider 4).
- (N125 parked) Draw/slide classifier on background vs cell crops, then LED-array physics augmentation if the shift is instrumental (outsider 3).

## Parked by review N133 (2026-12-09; results/N133-review-min8-80-shared-latent-lf-marker-a/ideas.md)
- Physical virtual-BF/DF optical bridge (low-rank 24-LED -> virtual BF+DF) into shared multi-donor stem (S-BIAD452 + S-BIAD505 + Cleanet PBMC); zero-shot transfer falsifier first (~3-4 GPU-h).
- Per-cell differentiable light-field autofocus + QPI/DPC/Mie stem + physics-coupled D4 equivariance + stride-1/log-polar sub-micron branch (~6 GPU-h).
- Source-OOF variance-weighted dense DKD (`--holdout-split` OOF plain teachers + all-leukocyte Cleanet refinement, never in-sample `--dump-train-preds`) (~4 GPU-h).
- 0-GPU-h v10 label-defect audit (`b01` CD19 87.3% xfit variance loss, `b01` HLA-DR autofl over-subtraction `r=-.638`) + source-OOF plain ensemble pruning for user decision.

## Parked by review N141 (2026-12-11; results/N141-review-2-min8-80-and-6-lineage-classific/ideas.md)
- Steerable illumination-physics basis (`9 NA rings + Mie slopes + phase Laplacian`) + stride-1/2 stem + 8-way exact $D_4$ anti-diagonal equivariance (~3.5 GPU-h).
- External 24-subpopulation Cleanet+S-BIAD452 GMM marginal likelihood + FIFO-queue `1 - r` + source-draw 1D-Wasserstein quantile matching (~2.5-3.0 GPU-h).
- Empty-FOV residual-correlation teacher pruning (AGRE-KD) + HCD orthogonal nuisance head (`0 GPU-h` CPU check + ~1.5 GPU-h).
- Split `[z_shared, z_LF-only]` 3-instrument encoder across multi-donor S-BIAD452 + PBMC-gated Cleanet + BSCCM (~4.0 GPU-h).
- Cross-optical-modality masked high-NA DF / phase Laplacian reconstruction SSL (~7.0 GPU-h; contingent on N129 final score).
- **Goal re-scoping decision for user (Review #2):** `min8 >= 0.80` is blocked unconditionally on raw v10 `CD19`/`CD56` (`N126` `r_max <= 0.749/0.763`) and cross-donor `S-BIAD452` (`0.451-0.540`). Present 3 re-scoping options: (1) cross-donor jointly-measured `S-BIAD452` + `Cleanet` marker alignment + BSCCM 6-lineage classification (`bal_acc`, `PR-AUC`, `pair_mean`), (2) `min` over model-limited BSCCM markers (`HLA-DR, CD123, CD45, CD3`) + `wf_min8` (`> 0.52`), or (3) explicit v11 local-background relabeling of `CD19`/`CD56` validated against unstained null + external flow.

## Parked by review N152 (2026-12-14; results/N152-review-3-min8-and-6-lineage-classificati/ideas.md)
- Cross-family (`ConvNeXt <-> SuperBloom-L`) unlabeled-source distillation restricted to clean targets (`HLA-DR`, `CD123`, `CD45`, `CD3`, `CD14`, `CD16`, `lin`) (~4 GPU-h).
- Physics-aligned 3-ch optical basis `[BF, DF, |DPC|]` + DOFA illumination-coordinate optical adapter / radial-shell pooling (`~8 GPU-h`).
- Cross-Illumination Optical Transfer (CIOT) + `S-BIAD4278` Remoscope 22-donor whole-blood SSL (`~12+ GPU-h`).
- Prototype-anchored GMM-MoE unified marker/lineage decoder initialized from Cleanet/S-BIAD452 cluster means (`~3 GPU-h`).
