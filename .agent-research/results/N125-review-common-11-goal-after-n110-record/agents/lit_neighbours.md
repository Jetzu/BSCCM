# lit_neighbours — what beats single-source training in image -> molecular-readout regression under batch/donor shift
Agent: read-only literature agent, 2026-12-09. Tools: WebSearch + WebFetch (live). All quotes below were returned by WebFetch from
the cited URL. WebFetch caps quotes at about 125 characters, so most are sentence fragments. Numbers not in a quote are marked
"(table, via WebFetch summary)". Anything I could not open is marked [unverified].

## 0. Bottom line
1. **Moving the representation, data scale and data diversity is what transfers; changing the readout or loss on one source does not.**
   Across the neighbouring fields, the gains that survive a held-out patient, site or batch come from the encoder (bigger or more
   in-domain pretraining) and from training on many sources. Losses and alignment methods applied to the same data usually tie with
   plain training (ERM, empirical risk minimisation) or lose to it. This matches BSCCM N085/N103/N110 (SSL helped) and N114-N120
   (losses = an extra seed).
2. **(i) External, partly overlapping datasets help when source identity is modelled explicitly, not when everything shares one trunk.**
   The approaches that work give each source its own bias term or token on top of shared weights, then predict with the shared part
   (Khosla 2012; CellPainTR 2025). Naive pooling across datasets can fail outright: Cell Painting -> L1000 models showed "poor
   translatability ... across datasets". BSCCM's N081 (shared trunk with S-BIAD452, GOAL -.0057) is the naive-pooling case.
3. **(ii) CLIP-style image <-> profile alignment is mixed, and recent negative evidence is specific to regression.**
   - In favour: BLEEP beats ST-Net on one held-out liver slice.
   - Against: the HESCAPE benchmark (patient-level splits) finds that contrastive pretraining did NOT improve expression regression
     over the base image encoders, and names batch effects in the molecular modality as the cause.
   - The one clearly positive multi-site regression case (brain age) is mainly a data-scale effect: external MAE (mean absolute
     error) 3.76 -> 2.25 when going from single to merged datasets.
4. **(iii) Batch-conditional decompositions are the best-supported way to use heterogeneous sources** (shared weights plus
   per-source bias vectors or source tokens). DANN/CORAL-style invariance alignment ties with or loses to ERM (RxRx1-WILDS).
5. **Why tweaks on a single source plateau: underspecification plus shared inductive bias.** Seeds of one pipeline make strongly
   correlated errors. Errors decorrelate only when the training method or the pretraining data differ (Gontijo-Lopes 2022;
   Mehra 2024). BSCCM's residual r .86-.96 between members (K049) is that regime.

## 1. Evidence by field

### 1a. H&E -> spatial transcriptomics (closest analogue to "one draw -> held-out draw")
- **HEST-1k** (Jaume et al., NeurIPS 2024 D&B), https://arxiv.org/html/2406.16192v2
  - Splits: "To avoid train/test patient-level data leakage, we use patient-stratified splits".
  - Encoder scale is what matters: "Performance increases with model size following a logarithmic scaling law" (R=0.81, P<0.01).
    Data scale: "increasing the number of patches moderately correlates with the average performance" (R=0.48, P=0.13).
  - In-domain pretraining matters: "ResNet50 (IN), the only model that was not pretrained on histology images, leads to the lowest
    performance". Average Pearson H-Optimus-0 .4146 vs ResNet50-IN .326 (table, via WebFetch summary).
  - Batch effects are acknowledged but not solved: "batch effects (on both the imaging and transcriptomic sides) can be significant
    across samples"; "this study does not explore batch effects quantification or mitigation".
  - Relevance: the only robust lever reported is the in-domain encoder, the same as BSCCM N110.
- **BLEEP** (Xie et al., NeurIPS 2023), https://ar5iv.labs.arxiv.org/html/2306.01859
  - Method: CLIP-style image <-> expression embedding, then prediction by retrieving and averaging reference profiles.
  - Test set: one held-out slice, "one of the slices (slice #3) is randomly selected to be held out for testing", from "four
    consecutive 16 micrometer thick slices" (same donor).
  - Mean r on HVG (highly variable genes): BLEEP .173±.011 vs ST-Net .091±.007 vs HisToGene .071±.011 (table, via WebFetch summary).
  - Claim: "BLEEP is the least prone to potentially introduce batch effects between samples".
  - Caveat in the paper: "the variance of BLEEP expression predictions is in general underestimated".
  - Relevance: this is a within-donor split, so it says nothing about cross-donor transfer.
- **HESCAPE** (2025 benchmark of cross-modal contrastive pretraining), https://arxiv.org/html/2508.01490v2
  - Patient-level splits: "Patient-based stratification was employed for each dataset".
  - Result: "the baseline H0mini achieves the best performance in the ImmOnc, Breast, and Lung datasets"; on the 5K panel, baseline
    Gigapath PCC .338 vs contrastive DRVI-Gigapath .277 (table, via WebFetch summary).
  - Explanation offered: "We identify batch effects as a key factor that interferes with effective cross-modal alignment"; "the
    strong batch effects present in the gene expression modality may skew the image encoder's learned representations".
  - Relevance: this is the most direct test of (ii) on a regression readout, and it is negative. Contrastive alignment imports the
    label-side batch structure into the encoder. In BSCCM the label side also carries draw effects (antibody amounts, K049).
- **CHRep** (arXiv 2604.21573, 2026), https://arxiv.org/html/2604.21573
  - Evaluation: leave-one-slide-out. Motivation: "Slide-level appearance and protocol variations can perturb visual features".
  - Method: frozen encoder + gallery retrieval estimate + residual correction, "fitted on the training slides".
  - PCC(ACG): HER2+ .2733 vs mclSTExp .2259. Ablation: estimate-only .2460 -> +correction .2733 (via WebFetch summary).
  - No explicit slide/batch decomposition.
- **OmiCLIP / Loki** (Nature Methods 2025, DOI 10.1038/s41592-025-02707-1), PMC12240810. Contrastive model over 2.2M patches from
  1,007 samples. The robustness claim comes from search snippets only [unverified: no per-cohort ablation of contrastive vs
  regression was read].

### 1b. Cell painting -> gene expression
- **Haghighi et al. 2022** (Nature Methods), https://pmc.ncbi.nlm.nih.gov/articles/PMC10012424
  - "59 landmark genes are well-predicted in at least three of the four datasets" (out of 978).
  - Cross-dataset transfer (LUAD <-> LINCS, both A549 cells) "indicates poor translatability of the models across datasets".
  - Relevance: even the same cell line under different experiments/batches does not transfer, the exact BSCCM failure mode.
- **CellPainTR** (arXiv 2509.06986), https://arxiv.org/html/2509.06986v1
  - Batch-conditional transformer: one learnable [SRC] token per source (vocabulary = number of sources), trained jointly so the
    model can "adjust for source-specific batch effects".
  - Unseen source: "CellPainTR was applied without any fine-tuning via a proxy token" (the most similar source by metadata).
  - Results on the unseen Bray et al. data: overall .40 vs baseline .26, ComBat .26, Harmony .25. Batch-correction aggregate .66 vs
    .43 (Harmony). Biology mAP only .07 vs .05 (via WebFetch summary).
  - Relevance: this is design (iii) and it does transfer to an unseen source, but the gain is mostly in batch mixing and small on
    the biological readout.
- **RxRx1-WILDS** (siRNA classification, test on unseen experimental batches), https://wilds.stanford.edu/leaderboard and the
  CausIRL paper https://arxiv.org/pdf/2206.11646 (search snippet, not opened in full): ERM 29.9, CORAL 28.4, MMD 28.2,
  GroupDRO 23.0; "all models perform worse than simple ERM" [snippet-level quote].
  - Relevance: matches BSCCM's refuted DANN/CORAL/OT attempts (N010/N011/N020/N056).
- **Interventional Style Transfer** (Pernice et al., CVPRW 2023), https://par.nsf.gov/biblio/10410103
  - On batch-held-out replicate tests: "both naive and contemporary baselines designed to ward against confounding, collapse to
    random on these tests"; IST "substantially improves OOD generalization".
  - Method: style transfer between replicates, so that nuisance (batch) and cause are decorrelated in the training data.
  - No numbers were read [numbers unverified].
- **MAE scaling for microscopy** (Kraus et al., CVPR 2024), https://arxiv.org/abs/2404.10242 (search snippet): "as much as an
  11.5% relative improvement when recalling known biological relationships". Larger in-domain SSL beats weak supervision.

### 1c. Virtual staining / in-silico labelling
- **Tonks et al. 2024**, "Can virtual staining for high-throughput screening generalize?", https://arxiv.org/abs/2407.06979v3
  - Data: "772,416 paired bright-field, cytoplasm, nuclei, and DNA-damage stain images".
  - "models trained on ovarian or lung cell samples often perform well"; "those trained on breast cell samples consistently show
    poor generalization".
  - Training on non-toxic samples "leads to improved performance across all evaluation levels compared to training on toxic".
  - Relevance: which source you train on matters a lot. Transfer is asymmetric, like b10 .713 vs b01 .694.
- **Cytoland / Robust virtual staining of landmark organelles** (Liu et al., bioRxiv 2024.05.31.596901). The page was bot-blocked.
  A later paper summarises that "data augmentation and self-supervised pretraining improved robustness across imaging
  parameters, cell states, and cell types" (via https://arxiv.org/pdf/2611.02324, search snippet) [unverified verbatim].
- **Label-free leukocyte marker prediction** (DeepIFC, Timonen et al.; bioRxiv 10.1101/2022.08.10.503433). Search snippet: CD3
  r=.87. The full text was 403, and I found no cross-donor result [unverified].
  - I found no published label-free WBC -> marker regression that reports donor-held-out transfer. BSCCM's cross-draw setting
    appears unaddressed in the literature (search: "label-free white blood cell ... held-out donors"). The closest are
    leave-one-donor-out T-cell activation classification studies [snippet only].

### 1d. Multi-site medical-imaging regression
- **Robust brain age with contrastive learning** (arXiv 2507.01794v2), https://arxiv.org/html/2507.01794v2
  - Data scale and diversity: "By increasing the training set size, we are able to almost halve the external prediction error".
    External MAE 3.76 (single dataset) -> 2.25 (merged) (table, via WebFetch summary).
  - Site: the contrastive regression loss "maintained a low balanced accuracy (<6%) in predicting acquisition site", vs L1
    9.33% -> 5.40% site balanced accuracy on merged data (table, via WebFetch summary).
  - Relevance: the external gain is driven by multi-site data. The contrastive-regression loss mainly stops the encoder from
    absorbing site identity as data grows.
- **Khosla et al. 2012, Undoing the damage of dataset bias** (ECCV), https://people.csail.mit.edu/khosla/papers/eccv2012_khosla.pdf
  (snippet). Jointly learns shared "visual world" weights plus one bias vector per dataset, and tests with the shared weights on
  an unseen dataset. It beats pooled training ("better results than a classical SVM that ignores bias", search-snippet
  paraphrase) [unverified verbatim]. This is the canonical (iii) decomposition and costs almost nothing to implement as
  per-source heads.

## 2. Why single-source readout/loss tweaks plateau
- **D'Amour et al. 2020/JMLR 2022**, https://ar5iv.labs.arxiv.org/html/2011.03395
  - Definition: "An ML pipeline is underspecified when it can return many predictors with equivalently strong held-out
    performance in the training domain".
  - Seeds: "variation on some ImageNet-C tasks is an order of magnitude larger than variation in iid performance". iid
    ResNet-50 75.9%±0.11.
  - Retinopathy: seeds differ more on a held-out camera type (z=2.47, p=.007).
- **Gontijo-Lopes et al. ICLR 2022**, https://arxiv.org/abs/2110.12899
  - Pairs with more divergent training methods produce "increasingly uncorrelated errors"; they "specialize in subdomains of the
    data, leading to higher ensemble performance".
  - "with just 2 models (each with ImageNet accuracy ~76.5%), we can create ensembles with 83.4%".
- **Mehra et al. 2024** (agreement-on-the-line for foundation models), https://arxiv.org/abs/2404.01542
  - In fine-tuned foundation models, "only random head initialization is able to reliably induce agreement-on-the-line".
  - Diversity also arises from models "pretrained on different datasets but finetuned on the same task".
- **Synthesis.** BSCCM members share one SSL corpus and one label source, so their errors are correlated (r .86-.96).
  - In D'Amour's terms, the cross-draw direction is one the training data does not specify. Every member resolves it the same
    way, through the shared inductive bias of the shared pretraining.
  - Loss changes on the same data (RNC, DSU, stacking) move a model inside that same equivalence class, which is why each
    = an extra seed.
  - Only new information moves the goal: new pretraining data or objective, or new labelled sources. That information either
    re-specifies the direction or decorrelates the members.
- **Model Ratatouille** (Ramé et al., ICML 2023), https://arxiv.org/abs/2212.10445
  - Method: "recycle the multiple fine-tunings of the same foundation model on diverse auxiliary tasks", using them "as
    initializations for multiple parallel fine-tunings on the target task", then "average all fine-tuned weights".
  - Result: it "improves the state of the art on the reference DomainBed benchmark".
  - This is a concrete way to inject an external dataset (i) without a shared-trunk loss.

## 3. Ideas for BSCCM (inductive: no draw-1 images in training)

### Idea A — Shared + per-source decomposition across BSCCM and S-BIAD452 donors ("undo-bias" heads + source tokens)
- **Mechanism.**
  - Train one ConvNeXt (init from the N110 SSL checkpoint) on BSCCM draw-train plus S-BIAD452 donors. S-BIAD452 is ImageStream
    with 3 donors and 9 markers; only the overlapping markers are supervised (masked loss).
  - Each source/donor gets a learned input-stem adapter (instrument), a source token or FiLM, and a per-source affine on each
    marker head (label scale: antibody amount, LED brightness).
  - The shared head = w0; each source head = w0 + Δ_s, with an L2 penalty on Δ_s (Khosla 2012). Predict the test draw with w0
    and the BSCCM instrument adapter only.
- **Why it moves the shift.**
  - N081 failed because one shared trunk and head had to fit incompatible label scales and instrument looks, so S-BIAD452
    pulled the head away from BSCCM.
  - The decomposition lets donor-specific label calibration and instrument style go into Δ_s and the adapters. The shared w0 then
    has to explain the marker-image relation that is consistent across ≥4 donors, which is the "intrinsic" factor the diagnosis
    asks for. Evidence: Khosla 2012; CellPainTR (an unseen-source proxy token beats ComBat/Harmony, .40 vs .26).
- **Expected gain (reasoned).**
  - Upper bound: the N109 equal-budget draw-mixing gain of +.015 on b01. That bound came from the same instrument and a real
    second draw.
  - A foreign instrument with a 3-donor set gives a much weaker signal. I expect +.000 to +.006 on GOAL; the
    CellPainTR-on-biology analogue (mAP .05 -> .07) suggests small gains.
  - Most likely to show on CD markers shared with S-BIAD452.
- **Cheapest falsifier (~12 GPU-h).** Run inside S-BIAD452 first (this is diagnosis falsifier (b)): leave-one-donor-out,
  compare (a) one donor, (b) pooled two donors, (c) two donors + decomposition (predict with w0).
  - If (c) ≤ (b) ≤ (a) + noise, or there is no cross-donor drop at all, drop the idea.
  - Only if (c) > (b) by more than 1 SD, run on BSCCM b01 (2 ConvNeXt-L members, ~30 GPU-h).
- **Build cost.** About 1 day: masked multi-target loss, a per-source affine/Δ head, a source-indexed FiLM stem, and a data
  loader for S-BIAD452 (already ingested for N081).

### Idea B — Decorrelate ensemble members through pretraining diversity, not seeds
- **Mechanism.** Add members whose SSL encoder differs in corpus or objective, then fine-tune each identically on BSCCM:
  - BSCCM-only (current);
  - BSCCM + S-BIAD452 + other public label-free blood-cell images (SSL only, no labels; test-draw images excluded);
  - a different objective (MAE vs the current one).
  Select members by low residual correlation on a held-out source split, then ensemble.
- **Why it moves the shift.** Gontijo-Lopes: divergent training methods give "increasingly uncorrelated errors", up to +6.9 pp
  for 2 models. Mehra: models "pretrained on different datasets" diversify where seeds do not. BSCCM residual r .86-.96 leaves
  little to average out. Lowering r to about .75 on the draw-shift direction directly cuts the shared error.
  - Note: N091 (DINO, flat) was judged as a single model, not by its value as a decorrelated ensemble member.
- **Expected gain (reasoned).**
  - Ensemble variance reduction scales with (1-r). Going from r=.9 to .8 roughly doubles the averageable error variance.
  - Previous member additions gave about +.001 at r≈.9, so +.002 to +.006 is plausible. Gains need ≥ .006 to clear noise.
- **Cheapest falsifier (~20 GPU-h).** Take one existing alternative-SSL encoder (e.g. the N091 DINO checkpoint if kept) plus
  one new MAE run, fine-tune 1 member each, and measure residual r against E14 members on the source split.
  - If r stays > .85, stop.
  - If r < .8, add the member to E14 and score GOAL.
- **Build cost.** Low: SSL and fine-tuning scripts already exist; only the corpus/objective switch and a residual-correlation
  script are needed.

### Idea C — Ratatouille-style auxiliary-task initialisations from external labelled data
- **Mechanism.**
  - Fine-tune the N110 SSL encoder on auxiliary supervised tasks: S-BIAD452 marker regression, and S-BIAD452 / BSCCM lineage
    or other-slide-type tasks using only the training draw.
  - Use each resulting encoder as an initialisation for a BSCCM target fine-tune, then weight-average (same SSL root, so the
    weights are linearly connected) or ensemble.
- **Why it moves the shift.** External donors' supervised gradients shape features without forcing a shared head (unlike N081).
  Diversity comes from the auxiliary tasks, the mechanism Ramé et al. credit for their DomainBed SOTA.
- **Expected gain (reasoned).** Smaller than A if A works, but it needs no decomposition design: +.000 to +.004. It is mostly a
  diversity gain, overlapping with B.
- **Cheapest falsifier (~15 GPU-h).** One auxiliary init (S-BIAD452 regression, 3 GPU-h), then one BSCCM fine-tune.
  - Compare against a plain member on GOAL and on residual r vs E14.
  - If the member = a seed (Δ within ±.0027 and r > .85), stop.
- **Build cost.** Low (reuses the N081 loader and the standard fine-tune).

### De-prioritised (from the evidence)
- **CLIP image <-> marker-profile alignment as a pretraining stage.** HESCAPE found it did not improve regression under
  patient-level splits, and blamed molecular-side batch effects. BSCCM labels carry per-draw antibody and brightness effects
  (K049), so alignment would likely import them.
  - Only worth trying if the profile encoder sees several donors with per-donor normalisation, i.e. after Idea A shows donor
    signal.
  - BLEEP-style retrieval readouts ≈ kNN on frozen features, already flat in N087.
- **DANN/CORAL/GroupDRO invariance losses.** These tie with or lose to ERM on RxRx1-WILDS and were already refuted locally.

## Sources
https://arxiv.org/html/2406.16192v2 · https://ar5iv.labs.arxiv.org/html/2306.01859 · https://arxiv.org/html/2508.01490v2 ·
https://arxiv.org/html/2604.21573 · https://pmc.ncbi.nlm.nih.gov/articles/PMC12240810/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC10012424 ·
https://arxiv.org/html/2509.06986v1 · https://wilds.stanford.edu/leaderboard · https://arxiv.org/pdf/2206.11646 ·
https://par.nsf.gov/biblio/10410103 · https://arxiv.org/abs/2404.10242 · https://arxiv.org/abs/2407.06979v3 · https://arxiv.org/pdf/2611.02324 ·
https://www.biorxiv.org/content/10.1101/2022.08.10.503433v2 · https://arxiv.org/html/2507.01794v2 ·
https://people.csail.mit.edu/khosla/papers/eccv2012_khosla.pdf · https://ar5iv.labs.arxiv.org/html/2011.03395 ·
https://arxiv.org/abs/2110.12899 · https://arxiv.org/abs/2404.01542 · https://arxiv.org/abs/2212.10445
