# Ideas

idea · mechanism · cheapest test · status open|testing|promising|dead(why)

- simulated-mosaic transitivity test · split L channels into a pseudo-"G" (BF+DPC+phase) and a pseudo-pivot (darkfield) on stained cells; train only pseudoG-pivot pairs on set A and pivot-M on set B; test pseudoG->M where truth exists vs direct supervised · measures the transitive gap with ground truth · CPU/1 GPU, existing pack · open
- population-level check on batch 0 · same cell isolation gives 10,015 Giemsa cells and 10,210 'all' cells; predicted marker distribution on Giemsa cells vs measured distribution (W1 per marker, gate-class fractions) · zero new data · open
- lineage-consistency anchor · DinoBloom classifier trained on EXTERNAL Giemsa datasets (Acevedo/Matek) labels BSCCM Giemsa cells (neutrophil/eosinophil/mono/lympho); check predicted markers are lineage-consistent (CD16 hi neutrophils, CD14/HLA-DR monos, CD3/19/56 lymphos) · independent of L->M chain · open
- autofluorescence as extra label-free channel · 6-ch fluorescence images exist for Giemsa cells too (unstained = autofluorescence) · part of L · open
- wet-lab ground truth ask · sequential antibody fluorescence THEN Wright/Giemsa on the same slide (BSCCM hardware) for a few thousand cells would give true G-M pairs · supervisors · open
- shared-latent head transfer vs distillation · latent cell state Z; if GS and LF encoders estimate the same Z coordinates (JEPA/PRH theorem, arXiv 2610.39302), a marker head trained on LF applied to rotated GS embeddings can exceed the LF->MK ceiling on Z components LF sees noisily; distillation cannot · simulated mosaic (sharp vs weak LED subsets) with truth + autofluorescence on real GS cells · open
- cross-illumination JEPA for LF · views = disjoint LED-pattern subsets of the same cell (physical "good views", not synthetic aug) vs augmentation-only SSL · prediction: higher GS<->LF mutual-kNN and better few-pair Procrustes alignment · 2 SSL runs ~20 GPU-h · open
- autofluorescence as real same-cell molecular ground truth on GS cells · autofl measured on all unstained cells incl. the 15.7k GS cells -> GS->(LF)->autofl checkable vs truth · minutes once heads exist · open
- PRH diagnostic · mutual-kNN + whitened Procrustes GS(DinoBloom)<->LF with 100/1k/10k pairs vs SigLIP adapter · minutes · open
- spatial artefact audit for ALL targets · position-only GBM (region-blocked) per slide x target; if markers also carry position signal, add position-detrended targets and a position-adversarial term to the LF encoder · CPU minutes · testing (N012b)
- slide-position covariates in the model · feed (FOV x,y,z) as nuisance input to heads only (not encoder) so position-driven variance is absorbed explicitly; evaluate on detrended targets · cheap · open
- re-unmix batch-1 'all' grp:CD123/HLA-DR/CD14 from raw 6-ch with per-batch single-slide spectra · would recover the masked v5 labels · parked (N023: in batch 1 CD16-only crosstalk q90 87.8 exceeds the 'all' pooled-A q90 41.9; Codex NNLS refits flip sign with the chosen basis -> ill-conditioned; never pick a basis by whether it restores the expected contrast)
- reliability-weighted loss per (batch, target) · down-weight labels with low dye SNR / weak subset detection (batch-1 HLA-DR SNR 1.2, CD56 dim both batches) instead of masking · weights from N023 label_qc.csv, 2 GOAL runs · open
- v5 teacher -> GS chain · autofl per-slide normalisation removes slide fingerprints the teacher could learn; may fix the asymmetric GS cross-slide autofl (b1->b0 .32 vs .65) · teacher FOV run on v5 + 2 students · open
- student ensembles / multi-seed for teacher comparisons · GS-student seed spread (PBC eos CD16 .96 vs .36, MLL23 .85 vs .75) exceeds teacher effects -> rank teachers on >= 3 student seeds or a seed-ensembled student · ~1 GPU-h per teacher · open
- autofl training labels from unstained slides only · stained-slide autofl carries co-stain contamination (class relations reverse between slides, N023 F4); a clean autofl target may also help the GS chain whose truth is unstained-slide autofl · 1 FOV + 1 batch run · open
- virtual Wright staining as a data engine · train LF->GS image translation on the 15.7k real LF<->GS pairs, render synthetic Giemsa images for the ~350k marker-labelled cells, train GS->MK SUPERVISED on (synthetic GS, measured markers) and validate on real GS via autofl truth + clinical contrasts; turns the transitive chain into paired data (risk: generator hallucinates marker-correlated texture -> check with held-out real GS and a generator-free control) · 1 conditional diffusion/UNet run (~10 GPU-h) + student · open
- input resolution for lymphoid subsets · cell ~41 px detection circle in 128 px crops; ResNet stem /4 leaves ~10 px per cell at layer1 -> zoom / no-maxpool (N026) · testing
- AdaBN / test-time BN for new isolations · recompute BN stats on unlabelled new-batch images · dead (N026: -.005 to -.011 on all 4 v5 checkpoints; flat-field input normalisation already absorbs the batch shift)
- learning from label proportions with clinical cohorts · N034-B: set-level matching identifies per-cell markers only through varying set composition; patient cohorts with smear images + per-patient flow-cytometry immunophenotype percentages (many donors, strongly varying composition) would supply exactly that bag-level signal for Giemsa->marker without any paired cell · search public smear+flow datasets; LLP loss on the Giemsa student · open
- same-cell wet-lab design with coarse registration · N034-B v2: same-cell random sets of 16 keep 90 % of the paired mean r (lineage markers ~97 %, autofl/CD19 only 50-60 %) with a bag-mean learner -> a markers-then-Giemsa run on the same slide may tolerate FOV-level instead of cell-level matching for lineage markers; NOT for dim markers; scalar linear bench only · open
- label detrend v7 · v4 HGB position detrend overfits split-0 FOVs (N034 check3 F6: FOV-mean variance share lower on fitted FOVs, e.g. CD19 .34 vs .54); replace by a smooth cross-fitted model kept only if it generalises to held-out FOVs (as fm_prep image gain), re-score GOAL · open
- 2026-11-12 (N035 post-hoc): image-generation yardstick v2 -- fit the image->label readout per draw on real split-0 images of the TEST
  draw (an evaluation instrument only, the generator never sees it) so draw-specific spectra (HLA-DR transfers at .11 across draws)
  stop contaminating cross-draw image scores; and condition the generator on a per-draw spectral token learnt from unlabelled
  fluorescence statistics. Cheap: readout refit on CPU from saved eval readouts? (needs per-cell real/sample integrals, in per_cell.npy).
- 2026-11-12 (N039 QC fail): label v8b -- per-cell background ONLY for the dim dye channel targets (CD3/CD19/CD56), v5 elsewhere; a NEW
  pre-registration needed (criterion (a) as "<= .05 or <= v5's own value", draw-1 CD19 bimodality dropped as unattainable in any
  version) -- this is a post-hoc candidate after seeing N039's QC, so it needs the user's go and its own frozen criteria. · open

## 2026-11-18 (N060-N062 interim, per-target gains vs 2-seed r50 control; n060_per_target.csv)
- Gains are COMPLEMENTARY and match each design: twopart -> CD123 +.037, grp:CD45 +.019; panel head -> pooled groups +.014/+.015/+.031
  (singles -.01..-.02); fov-re (1 seed) -> CD19 +.029; pair loss -> CD56 +.019, grp:CD45 +.017 (but its FOV sampler costs -.007).
  Idea: a composite predictor fixed a priori by design (pooled targets <- panel head, dim singles CD123/HLA-DR/CD19/CD56 <- twopart
  (+ fov-re), other singles <- control) evaluated on FRESH seeds (s2) to avoid per-target selection bias; then as Cytoland-ensemble member.

## 2026-11-24 (while N085 runs)
- ConvNeXt-S zoom2 member (in-domain SSL encoder, --zoom 2): the r50 zoom2 view was a useful ensemble diversifier (N048/N055); combine
  architecture x view diversity. ~1.2 GPU-h for both directions. open
- ConvNeXt-B (88 M) with 120-ep in-domain SSL: larger encoders help when SSL data are larger (N078/N083: ConvNeXt-S b10 +.007 with 275k
  cells, b01 needed 2x epochs). ~2.5x ConvNeXt-S cost (~12 GPU-h per draw) -> only if N085 shows ConvNeXt members carry the ensemble. open
- ImageStream (S-BIAD452) as PRETRAINING only (IFC stem SSL or 9-marker supervised pretraining, then drop the stem and fine-tune on
  BSCCM with separate heads): N081 shared trunk + shared rows hurt (CD19 conflict); pretraining-only avoids head conflicts. open
- Joint decoding: single-stain training loses CD4-CD8 exclusivity (N080). Any joint-structure transfer to BSCCM needs either joint labels
  or a learned joint prior; a prior from external all-marker data is close to the declined exclusivity prior (user 11-17) -> ask first.

## 2026-11-27 (from N087 / N088)
- Class-conditional Giemsa -> marker matching (user 11-24, N087 arm F not run): Giemsa cell-type classifier -> class-mean marker profile,
  then within-class OT between Giemsa embeddings and marker profiles; endpoints = LF-teacher agreement, autofl, MLL23/PBC. open
- N088 portfolio still open: missing-marker completion from the measured marker (B-P1, sandbox gate first); field-of-view shortcut audit
  of LF<->Giemsa retrieval (C-P1, CPU); nested (Matryoshka) projection head (A-P2); cell-type mixture head with S-BIAD452 profiles (B-P2);
  DINO-style in-domain SSL and cross-slide positives as ensemble members (A-P3, C-P3). open
- 2026-12-08 (N110 running): if E14 lands between .7008 and .7021, the cheapest next step is more seeds of the strongest family
  (ConvNeXt-L plain s2/s3, ~35 min GPU each) as a separately pre-registered attempt; the L plain seed spread (.6768 vs .6835) is large
  enough that seed averaging inside the member may help more than another architecture. Check first on saved predictions whether
  E12 gains more from the L plain member or the L composite member (CPU, minutes).
- 2026-12-11 (Helma session, user question "one encoder instead of 14?"): distil E14-wcls0 into ONE ConvNeXt-B400 student.
  Evidence: a single plain B400 already matches the ensemble on min8 (3-seed .4096 +- .0243 vs E14-wcls0 .3908; N136 ctrl_b400_3s)
  and loses only mean8 .016 / legacy .018; N099/N108 dense E8 pseudo-label students recovered 1/3-1/2 of the ensemble gain
  (+.009 r50, +.013 ConvNeXt-S, legacy metric). Plan: teacher = E14-wcls0 dense predictions (13 targets) on every SOURCE-draw cell
  (inductive; never test-draw images), student = B400 plain recipe, 3 seeds x 2 directions; optional arm = per-family feature
  distillation via projection heads. Kill: student min8 < ctrl_b400_3s or mean8 gain < +.005. Cost ~ one N136 control
  (pre-register on JURECA; >25 GPU-h needs approval). open
