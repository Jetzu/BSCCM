# lit_crossdonor: how label-free -> immunophenotype predictors generalise across donors, draws and instruments
Agent: read-only literature agent, 2026-12-09. Tools: WebSearch, WebFetch, and the Europe PMC REST API through curl/python
(`https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=...&resultType=core` for abstracts, `.../{PMCID}/fullTextXML` for full text).
bioRxiv, PMC (www), Wiley and nature.com returned 403 or login redirects to WebFetch. Quotes marked (EPMC) are verbatim from the Europe
PMC abstract or full text. Quotes marked (WebFetch) are verbatim as returned by WebFetch. Anything only seen in a search-engine
summary is marked [unverified].
The sibling report `agents/lit_neighbours.md` covers non-blood neighbours (histology -> expression, Cell Painting, WILDS, contrastive
alignment such as HESCAPE and BLEEP). Those are not repeated here.

## 0. Bottom line
1. **No published system that regresses per-cell surface-marker intensity from label-free images reports a donor-held-out or
   draw-held-out test.** The closest are:
   - BSCCM itself.
   - The ICPR-2026 BSCCMNIST multi-task paper, which gives no split description for BSCCM.
   - DeepIFC (virtual fluorescence, ImageStream PBMC). Its abstract gives no donor split.
   The BSCCM b01/b10 protocol is therefore stricter than anything in this literature. Its cross-draw gap has no published
   comparison point.
2. **Donor-held-out evaluation exists only for label-free CLASSIFICATION, and in all such papers the gap is small for coarse classes.**
   - Nassar 2019: 13-donor subject-wise CV, B vs T F1 78%.
   - Doan 2020: held-out patients 88.6% vs leave-one-out 90.3%.
   - Wang 2020: held-out donor 4, accuracy 98.83%.
   The one mechanism these papers name for better cross-donor performance is **more training donors** (Wang 2020: "Having training
   data from five donors instead of four likely contributes to the improved performance"). None tested joint marker pretraining,
   cross-modal contrastive alignment or flow/CITE-seq priors for donor transfer. **Evidence for those mechanisms in label-free
   blood imaging is absent, not negative.**
3. **Cytometry itself treats cross-batch label shift as population-specific.** CytoNorm: "some sources of technical variation are
   strongly influenced by the amount of protein expressed on specific cell types, requiring several population-specific
   transformations". This matches K049/K051: per-draw antibody amounts differ, and the lymph HLA-DR<->CD56 relation differs between
   draws. A global affine label correction (to which Pearson r is blind anyway) cannot fix this; a per-population one can.
4. **Learned co-expression priors exist as software in cytometry (Infinity Flow, cyMAE) but have never been coupled to label-free
   images.** That makes them a novel lever for this project, not a replication.
5. **The best public multi-donor label-free + marker blood dataset is BBBC045** (ImageStream, 13 subjects, CC0). It has more donors
   than S-BIAD452 (3 samples) and is suited to the diagnosis falsifier (b) "donor-held-out split within external data".

## 1. Systems that predict markers or immunophenotype from label-free images: what they say about donors

| System | Modality / cells | Target | Donor handling | Source |
|---|---|---|---|---|
| Towards Label-Free Single-Cell Phenotyping Using Multi-Task Learning (arXiv 2605.14717, ICPR 2026) | BSCCMNIST 28x28 DPC | WBC class + marker regression | BSCCM split not described | https://arxiv.org/html/2605.14717v1 |
| DeepIFC (Timonen et al., Cytometry A 2023) | ImageStream BF+DF, PBMC | virtual fluorescence images | not stated in abstract | https://doi.org/10.1002/cyto.a.24770 |
| Lippeveld et al. 2020 (data = S-BIAD452) | ImageStream BF+DF | WBC class | cell-level stratified 5-fold CV | https://doi.org/10.1002/cyto.a.23920 |
| Nassar et al. 2019 (data = BBBC045) | ImageStream BF+DF | WBC class incl. B vs T | subject-wise CV over 13 donors; applied to 85 donors | https://doi.org/10.1002/cyto.a.23794 |
| Doan et al. 2020 | ImageStream BF+DF, bone marrow | ALL vs normal | held-out patients | https://doi.org/10.1002/cyto.a.23987 |
| Wang, Walsh, Skala, Gitter 2020 | NAD(P)H autofluorescence, T cells | activation | donor-wise nested CV + 1 fully held-out donor | PMC7065628 |
| Generalizable SSL for IFC leukocyte differential (Microsyst. Nanoeng. 2026) | custom IFC brightfield | WBC class | 3 independent datasets, frozen SSL encoder | https://doi.org/10.1038/s41378-026-01236-x |
| Label-free holographic IFC (Cytometry A 2026) | holographic IFC | T-cell activation class | not stated in abstract | https://doi.org/10.1002/cytoa.70008 |

Verbatim evidence:
- **arXiv 2605.14717** (WebFetch):
  - Headline result: "achieving a 91.3% WBC classification accuracy and a 0.72 Pearson correlation for CD16 expression regression
    on BSCCM".
  - The only explicit split is for BCCD: "We use the standard split of 9,957/2,487/2,487 for training/validation/test". BSCCM is
    described only as "BSCCM test split (1,418 cells)".
  - Table 4 Pearson r (WebFetch summary): CD16 .819, CD45 .799, CD3/CD19/CD56 .768, CD123/HLA-DR/CD14 .339.
  - Note: this is the same weak target family as the BSCCM deficit, here even WITHOUT a cross-draw split. That points to a per-cell
    information or label limit for HLA-DR on top of the draw shift.
  - No pretraining; "self-supervised pretraining" listed as future work (WebFetch summary).
- **DeepIFC** (EPMC abstract): "able to generate fluorescent marker images and learn morphological features from IFC brightfield and
  darkfield images ... the model is able to recognize red blood cells not seen during model training as a distinct entity."
  - Bulk-search snippet only [unverified]: "morphological differences between T cell subtypes were not found to be visible to the
    human eye in brightfield images".
- **Lippeveld 2020** (EPMC abstract): "Four human whole blood samples were assayed ... four ML classifiers were evaluated on
  stain-free imagery with stratified 5-fold cross-validation. On the white blood cell data set, the best obtained results were 0.778
  and 0.703 balanced accuracy for classical ML and DL" and "the DL approaches tested in this work do not outperform the approaches
  based on manually engineered features."
  - Implication for N081: S-BIAD452 has no donor-held-out baseline in its own paper, and its DL ceiling was low.
- **Nassar 2019** (EPMC full text PMC6767740):
  - On the split: "Subject-wise cross validation was performed in 13 iterations (the training data set contains 13 blood donors).
    In each iteration, the data set from one blood donor was separated for validation".
  - On why: "Shuffle and split means that all information is shuffled and then split into training and validation set. This method
    is prone to overfitting as the classifier has already seen blood cells from a particular subject in the training set".
  - On the result: "B and T lymphocytes, were distinguished from each other with an average F1-score of 78%".
  - On scale: "We validated the WBC analysis with unstained samples from 85 donors" (classifier "trained on the features from 13
    healthy blood donors"; validation = average counts within reference ranges, not per-cell accuracy).
- **Doan 2020** (EPMC full text PMC7213640):
  - "using only the label-free images (bright-field and dark-field) achieved a rate of 90.3% in leave-one-out testing (Fig. 2 A)
    and 88.6% on patient samples completely excluded from the training protocol".
  - Training pool: "Training/validation set contained pooled data of 19 entries from 15 patients."
  - On test data: "Test data were comprised entirely of withheld patient data. Before prediction or evaluation, the mean pixel values
    obtained from the training data sets were subtracted from the test data. No other processing or augmentation was applied."
  - So in a 15-patient pool the cross-patient cost for a coarse class is about 1.7 points.
- **Wang et al. 2020** (EPMC full text PMC7065628, J. Biophotonics):
  - Design: "all of our evaluation strategies train on images from some donors and evaluate the trained models on separate images
    from a different donor".
  - Result: "Performance of the pre-trained CNN with fine-tuning on held out donor 4 ... 98.83%".
  - Mechanism: "Having training data from five donors instead of four likely contributes to the improved performance."
  - Representation: "fine-tuning pre-trained CNN layers yields better performance than directly using off-the-shelf features."
  - **This is the only primary-source statement found that ties cross-donor accuracy to the number of training donors.**
- **SSL IFC 2026** (EPMC abstract):
  - "self-supervised contrastive learning framework pretrained on a non-annotated dataset comprising bright-field leukocyte images
    ... The pretrained feature extractor, frozen during downstream tasks ... achieves classification accuracies of 96.16%, 96.68%,
    and 92.24% across three independent datasets, performing comparably to supervised baselines (with differences of less than
    2%)".
  - This shows transfer across datasets, not a gain over supervised training. It is consistent with BSCCM (in-domain SSL = the only
    lever that moved GOAL: N085/N103/N110).

## 2. Mechanisms asked about: status of the evidence (blood, label-free)
| Mechanism | Evidence that it improves cross-donor accuracy | Verdict |
|---|---|---|
| Multi-donor training data | Wang 2020 (5 vs 4 donors, stated as "likely"); Nassar and Doan use 13-15 donors and show small cross-donor gaps for classes | weak, but the only positive signal |
| External datasets (joint training) | none in blood; BSCCM N081 negative | untested in literature |
| Joint image-marker pretraining | none (DeepIFC is supervised translation; 2605.14717 no pretraining) | untested |
| Cross-modal contrastive alignment | none in blood; neighbours mixed or negative (see lit_neighbours HESCAPE) | untested in blood, negative elsewhere |
| Flow / CITE-seq co-expression priors | none coupled to images; exists in cytometry (Infinity Flow, cyMAE) | untested |
| Label-side batch normalisation | cytometry standard (CytoNorm, CytofIn) | relevant to BSCCM's label-side shift |

Cytometry priors and normalisation (EPMC abstracts):
- **CytoNorm** (Van Gassen et al., Cytometry A 2020, https://doi.org/10.1002/cyto.a.23904):
  - On population-specific shift: "some sources of technical variation are strongly influenced by the amount of protein expressed
    on specific cell types, requiring several population-specific transformations to normalize cells from a heterogeneous sample.
    To address this, our approach first identifies the overall cellular distribution using a clustering step, and calculates
    subset-specific transformations on the control samples by computing their quantile distributions and aligning them with
    splines."
  - On the risk of naive alignment: approaches "limited to aligning marker distributions across subjects ... risk the removal of
    biologically relevant signals."
- **CytofIn** (Nat Commun 2022, https://doi.org/10.1038/s41467-022-28484-5): "low-variance controls, such as healthy samples and
  stable channels, are inherently homogeneous, robust against stimulation, and can serve as generalized anchors for batch
  correction."
- **Infinity Flow** (Becht et al., Sci Adv 2021, https://doi.org/10.1126/sciadv.abg0505): "combining hundreds of overlapping flow
  cytometry panels using machine learning to enable the simultaneous analysis of the coexpression patterns of hundreds of
  surface-expressed proteins across millions of individual cells".
  - This is structurally the same problem as BSCCM's one-marker-per-slide design: a shared backbone plus one exploratory marker
    per well or slide.
- **cyMAE** (Cell Rep Med 2024, https://doi.org/10.1016/j.xcrm.2024.101808; bioRxiv 10.1101/2024.02.13.580114):
  - "employs Masked Cytometry Modelling (MCM) to learn relationships between protein markers in immune cells solely based on
    protein expression".
  - "effectively identifies co-occurrence patterns of bound labeled antibodies" and is evaluated for "cell type annotation and
    imputation at the cellular-level".
  - Validated "across multiple studies using the same panel".

Donor-level morphological variance:
- **Blood Cell Painting** (bioRxiv 10.1101/2024.05.17.594648, EPMC abstract): "images of 50 million cells from 390 healthy blood
  donors ... A genome-wide association study of BCP-derived imaging-based cellular features revealed 93 significant associations
  across 30 genetic loci."
- So donor-specific immune-cell morphology is real and heritable. A 1-donor-per-draw training set cannot average it out.
- This is fluorescence (Cell Painting) imaging, not label-free.

## 3. Public datasets: label-free images + per-cell markers, blood, multiple donors (verified on the page)
| Name | URL | Size | Donors | Label-free channels | Markers | Licence |
|---|---|---|---|---|---|---|
| BBBC045 Human White Blood Cells v1 | https://bbbc.broadinstitute.org/BBBC045 | .cif 591.6 MB; TIFF montages 1.58 GB; CellProfiler features 170.6 MB | "The image set consists of 13 subjects" | brightfield, darkfield (ImageStream) | ground truth "obtained by gating based on the appropriate corresponding fluorescent channels"; paper: stained against "CD3, CD14, CD15, and CD19" (PMC6767740) | "CC0 1.0" |
| S-BIAD452 (Lippeveld / Saeys lab) | https://www.ebi.ac.uk/biostudies/studies/S-BIAD452 (API `/biostudies/api/v1/studies/S-BIAD452`) | not in metadata (37.8 GB per a third-party catalog [unverified]) | "3 whole blood samples" | 2 BF + DF (ImageStream) | CD15, Siglec8, CD14, CD19, CD3, CD45, ... (metadata text truncated at 700 chars; project says 9) | not shown in API metadata [unverified] |
| BSCCM | arXiv 2402.06191 | ~400k cells | 2 draws | 24-ch LED array | 8 markers | (project data) |

Notes:
- BBBC045 .cif files contain the fluorescence channels, so per-cell continuous intensities (CD3/CD14/CD15/CD19) should be
  extractable from them, not only the gated class [unverified: extraction not attempted].
- No public multi-donor CITE-seq/flow dataset with matched label-free images of the same cells was found.
- Not found / not verified: a public multi-donor LED-array, holographic or QPI immune dataset with per-cell markers.

## 4. Ideas for BSCCM (inductive; no test-draw data in training)

### Idea A: population-specific label harmonisation inside the source draw (CytoNorm-style), not global
- **Mechanism.** Within the TRAINING draw only, align per-slide label distributions per predicted population. Use cell type from the
  'all' slides or the model's lineage head, and quantile splines per (slide, population) to a source-draw reference, before
  training the regressors.
- **Why it moves cross-draw shift.** K049/K051 show the shift partly lives in the labels: antibody amounts differ (CD19 35%), and the
  lymph HLA-DR<->CD56 relation differs. CytoNorm says such technical variation is population-specific. A model trained on
  slide-confounded labels learns slide-specific mappings it cannot apply to the other draw. Harmonised labels give a cleaner
  cell-intrinsic target. This follows "clean labels, not inputs".
- **Expected gain.** Small: +.002 to +.006 GOAL. Pearson r per target is already invariant to global affine shifts, so the gain only
  comes from within-population nonlinear or slide-specific distortions. Plausible for HLA-DR/CD123/CD56.
- **Cheapest falsifier (0 GPU-h).** On the source draw, compute per (slide, population) label quantiles and check whether
  between-slide variance of population-conditional label medians is greater than 10% of within-population variance. If it is
  smaller, kill the idea. Then retrain 1 member (b01 only) on harmonised labels vs the same seed on raw labels: 1 member run.
- **Build cost.** About 1 day. Needs a population assignment, spline per group, and a re-export of labels.
- **Risk.** It removes real biology if populations are mis-assigned (CytoNorm's own warning).

### Idea B: learned co-expression prior as an output head (cyMAE / Infinity-Flow-style), fitted on many-donor flow data
- **Mechanism.**
  1. Pretrain a masked marker autoencoder on CD45/CD3/CD19/CD56/CD14/CD16/HLA-DR/CD123 per-cell vectors from public multi-donor
     PBMC flow or CyTOF data. The data are external; their identity is not verified here.
  2. The image model predicts the well-transferring markers (CD45/CD16/CD3/CD19 class, which carry r around .8 even in 2605.14717).
  3. The prior imputes the poorly transferring ones (HLA-DR, CD123, CD56) as E[marker | predicted others].
  4. Blend the prior's output with the direct image head.
- **Why it moves cross-draw shift.** The within-lymph HLA-DR collapse (.44 in-draw -> .10 cross-draw) suggests the image->HLA-DR map
  is draw-specific. HLA-DR conditional on lineage (B cells HLA-DR+, T cells mostly -) is a donor-robust biological relation if it is
  learned from many donors. This is a LEARNED prior from external jointly measured data, which the user allows, not hand-coded
  exclusivity. No published label-free system has tried it, so it is novel.
- **Expected gain.** HLA-DR and CD123 are 2 of 11 targets. Raising cross-draw HLA-DR r by .05 to .10 gives roughly +.005 to +.015
  GOAL. The upper bound is set by how much HLA-DR variance is lineage-explained.
- **Cheapest falsifier (0 GPU-h, CPU minutes).** Evaluation-only analysis on 'all'-slide labels:
  1. Fit E[HLA-DR | CD3, CD19, CD56, CD14, CD16, CD45] (GBM) on draw-0 'all' cells.
  2. Apply it to draw-1 TRUE lineage labels and report r.
  3. Repeat with the model's PREDICTED lineage markers as input.
  - If r(prior on predicted inputs) does not exceed the current HLA-DR head's test r, the idea is dead before touching external data.
  - If the oracle-input r is high but the predicted-input r is low, the bottleneck is lineage-prediction accuracy instead.
- **Build cost.** About 2 days including sourcing an external panel. BSCCM's own 'all' slides give a single-donor version for the
  falsifier.

### Idea C: donor-scaling test on BBBC045 (13 donors) before any further external joint training
- **Mechanism.** On BBBC045 BF+DF, train a small CNN (with the project SSL recipe) to regress per-cell CD3/CD19/CD14/CD15 intensity
  extracted from the .cif fluorescence. Train on k = 1, 2, 4, 8, 12 donors and test on held-out donors; also measure in-donor
  held-out cells.
- **Why it matters for cross-draw shift.** This measures directly whether the in-donor vs cross-donor gap shrinks with donor count
  (Wang 2020's "five donors instead of four" signal, Nassar's subject-wise argument). That is the diagnosis falsifier (b) with 13
  instead of 3 donors.
  - If the gap is about 0 at k = 1, donor shift is not generic: BSCCM's shift is staining/label-side, and Idea A or B should take
    priority.
  - If the gap closes with k, that is the quantitative case for multi-donor external data. Use it with per-source bias terms or
    tokens, not the N081 shared trunk.
- **Expected gain on GOAL.** None directly (diagnostic). It decides whether the external-data branch can plausibly reach .80. The
  gap from .70 to .80 is unreachable without new signal (diagnosis.md).
- **Cheapest falsifier.** k = 1 vs k = 12, one target (CD19), 3 held-out donors: about 3-4 GPU-h on 64x64 crops. Data are 591.6 MB
  .cif under CC0.
- **Build cost.** About 1.5 days. The .cif reader already exists from N081 (S-BIAD452 is also .cif).

### Not recommended from this search
- **Cross-modal contrastive image<->marker alignment as a cross-draw fix.** No blood evidence, and neighbours are negative for
  regression (lit_neighbours HESCAPE).
- **Test-time feature normalisation on the test draw** (Doan-style mean subtraction, AdaBN). It touches test-draw images and so
  conflicts with the inductive rule (K048 open ruling).

## 5. Sources (all opened unless marked)
- https://arxiv.org/html/2605.14717v1 (WebFetch)
- https://www.ebi.ac.uk/europepmc/webservices/rest/search (EPMC abstracts for DOIs 10.1002/cyto.a.24770, 10.1002/cyto.a.23920,
  10.1002/cyto.a.23987, 10.1002/cyto.a.23794, 10.1038/s41378-026-01236-x, 10.1002/cytoa.70008, 10.1002/cyto.a.23904,
  10.1126/sciadv.abg0505, 10.1038/s41467-022-28484-5, 10.1016/j.xcrm.2024.101808, 10.1101/2024.02.13.580114,
  10.1101/2024.05.17.594648)
- Europe PMC full text: PMC7065628, PMC7213640, PMC6767740
- https://bbbc.broadinstitute.org/BBBC045 (WebFetch)
- https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD452 (curl)
- Blocked (403 or login): biorxiv.org, pmc.ncbi.nlm.nih.gov, onlinelibrary.wiley.com, nature.com, cell.com
