# lit_crossdonor (literature agent, N113 review, 2026-12-08)

Tools worked (WebSearch/WebFetch, curl). Many publisher pages (PMC, Wiley, bioRxiv PDF, Nature) returned 403/anti-bot, so several
primary sources were read only as abstract/snippet. Provenance tags: [A]=arXiv/Europe PMC abstract or HTML page read via a fetch
summariser, [S]=search-engine snippet only. Quotes are as returned by those tools and are NOT guaranteed character-exact: re-open the URL
before citing in a paper.

## Bottom line
No primary source found reports a cross-donor / held-out-batch gain for label-free -> surface-marker (CD19/CD56/HLA-DR/CD123) regression.
Every label-free marker-prediction paper found is within-donor or leaves the split unstated. The only cross-batch gain numbers come from
neighbouring problems (Cell Painting classification, virtual staining), and the biggest of those come from test-time or multi-batch
mechanisms we are not allowed to use. Our own K032/N041/N042/N050 nulls are consistent with the literature's silence: image-nuisance
augmentation is not the lever.

## A. Label-free -> marker/immunophenotype papers (what they report)
1. BSCCM dataset paper (Pinkard, Liu, Nyatigo, Fletcher, Waller), https://arxiv.org/abs/2402.06191 [A]
   - No prediction benchmark. Appendix S1.5 'Known imperfections': "From slide-to-slide and batch-to-batch, there are variations in the
     average intensity of images in a given channel." LED119 "has very different average brightness between batch 0 and batch 1." For
     batch 1 cells stained with all antibodies the CD19 antibody amount was "35 percent of the amount used in other CD19 stains."
   - Two batches = biological replicates from distinct isolations on different dates. LABEL-SIDE shift (CD19 dosing) is documented by the
     authors: part of the CD19 cross-draw gap may be assay SNR, not image shift.
2. Nazir & Behera, arXiv 2605.14717 (2026), https://arxiv.org/html/2605.14717v1 [A]. 28x28 BSCCMNIST, DPC only, CNN+ViT.
   Table 4 as returned: CD16 r .819, CD45 .799, "CD3/CD19/CD56: 0.768", "CD123/HLA-DR/CD14: 0.339"; aggregate r .7263 (abstract says CD16 .72;
   inconsistent with Table 4). Split by donor/batch not stated; "No cross-batch evaluation". Augmentation: "horizontal flips and mild
   affine perturbations". WITHIN-DONOR-ish; do not use as comparator for our cross-draw .70.
3. DeepIFC (Timonen et al., Cytometry A 2023; bioRxiv 2022.08.10.503433), https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1002/cyto.a.24770 [A abstract]
   Imaging flow cytometry brightfield+darkfield -> marker images (Inception U-Net). Abstract: "We demonstrate that rarer cell types are
   predicted well when a balanced data set is used to train the model". Search snippets [S]: CD19 r=0.61 (AUROC .800), CD56 r=.53 (AUROC .805),
   CD8 r=.41; per-cell-type recall 54% (B cells) .. 92% (monocytes). Same dim-lymphocyte ordering as ours. Donor split not confirmed.
4. Nassar et al., Cytometry A 2019 (label-free WBC differential, 85 donors) https://pmc.ncbi.nlm.nih.gov/articles/PMC6767740 [S]
   "overfitting leads to high accuracy in the prediction, however, the trained model then fails in a realistic setting where the patient is
   not previously known to the classifier." Argues subject-wise CV; no numbers retrieved. Only qualitative support that shuffle splits inflate.
5. Kreiss et al., arXiv 2506.14449 (two-photon autofluorescence immune cells) [A]: 5-fold CV, "does not evaluate generalization to unseen
   donors"; number of animals not reported. Within-sample only.
6. Information-driven design of imaging systems, arXiv 2405.20559 uses BSCCM LED-array protein prediction (DenseNet121, GMM head) but its
   fetched abstract has no cross-batch result [A, no numbers].

## B. Cross-batch gains from neighbouring fields (reported OOD-batch numbers)
7. ABRA, arXiv 2603.05622 (2026), https://arxiv.org/html/2603.05622 [A]. Cell Painting siRNA classification, held-out batches.
   RxRx1-WILDS OOD total acc (no TTA): ERM 28.7, DSU 32.9, AdvStyle 21.2, ABRA 39.6 (+10.9 over ERM). RxRx1: ERM 70.3, ABRA 74.6.
   Mechanism: "models batch-level feature statistics as uncertainties", adversarial worst-case perturbation of feature mean/std at the deepest
   stage ("res4 ... achieves the highest accuracy"), angular margin + distribution alignment. Ablation: CE alone 32.3, CE+Arc ~37.0, full 39.6.
   With TTA: AdaBN 40.4 on OOD (RxRx1: AdaBN 86.0 vs 70.3 ERM) = the single biggest jump in the table but it uses test-batch statistics
   (transductive; excluded for us). Largest INDUCTIVE gain = feature-statistics perturbation (DSU +4.2, ABRA +10.9 abs acc).
8. Batch-aware normalization, bioRxiv 10.1101/2022.10.14.512286 (Incorporating knowledge of plates in batch normalization) [S]: "BEN results in
   performance gains regardless of machine learning strategy" on RxRx1-WILDS. 403 on full text; no numbers. Also needs batch id at test.
9. RxRx1, arXiv 2301.05768 [S]: defines task "learning to classify the genetic perturbation ... in a set of experimental batches held out from training".
10. Paired-view Cell Painting study, arXiv 2609.12761 [S]: "density augmentation recovers only 8% of the cross-batch gap on RxRx3-core."
    (Augmentation alone closes little of the batch gap.)
11. Tonks et al., arXiv 2407.06979v3, https://arxiv.org/html/2407.06979v3 [A]. Virtual staining across phenotype/cell-type shift (GSK, 772,416 imgs).
    Not batch. "training on non-toxic samples alone can lead to both good generalization"; "a reduction in the highest N-MAE from 0.3 to 0.18";
    DNA-damage stain (the dim/specific one) "generalized worse than nuclei and cytoplasm"; "Pixel and instance metrics could look good while
    biological-feature errors stayed high". Tests no augmentation or multi-domain training.
12. Cytoland (Nat Mach Intell 2025; bioRxiv 2024.05.31.596901) https://www.nature.com/articles/s42256-025-01046-2 [S/A abstract]:
    "data augmentation strategies that make the virtual staining models invariant to nuisance changes in imaging parameters, and generalize
    them to a different phase contrast without requiring experimental training data" + self-supervised pre-training on all label-free images.
    Zero-shot PCC numbers NOT retrieved (403). Nuclei/membrane (bright, abundant) targets, not dim immunophenotype.
13. Christiansen et al., Cell 2018 (in silico labeling), https://research.google/pubs/in-silico-labeling-predicting-fluorescent-labels-in-unlabeled-images/ [S]
    Validated on external labs; no per-lab numbers retrieved.
Searched and NOT found: LED-array/Fourier-ptychography physics-based illumination augmentation for cross-device marker prediction; QPI/Raman
immunophenotyping with leave-one-donor-out numbers; any follow-up that trains BSCCM across batches.

## C. Synthesis: mechanisms by evidence strength
- Largest reported cross-batch gains: (i) test-batch statistic adaptation (AdaBN, +15.7 pts RxRx1) - banned; (ii) batch-aware normalization with
  batch id - not available for an unseen draw; (iii) multi-batch training (RxRx1/WILDS premise; our N106 both-draw +.032, N109 +.015 are the
  analogue, but unavailable under the inductive rule); (iv) inductive: feature-statistics (style) perturbation, ABRA/DSU, +4 to +11 acc pts.
- Input-space augmentation: small (paired-view 8% of gap; our N041 +.0025).
- Rare-population balancing helps rare-type prediction (DeepIFC).
- Dim markers are weak everywhere (DeepIFC B cell recall 54%; Tonks DNA-damage; our CD19 .40), consistent with an SNR/label ceiling.

## D. Ideas for our setting (all inductive)
I1. Representation-space batch-statistic perturbation (DSU/ABRA-style) with slides as pseudo-batches. SCALE: module.
  Mechanism: random/adversarial perturbation of per-channel mean/std of ConvNeXt stage features (deep stages), plus consistency across two
  perturbed views; treats the source draw's slides/FOVs as the set of "batches" so the head cannot lean on draw-specific feature scale.
  Why dim-marker bias: our shared bias is a draw-level shift in feature statistics that moves low-contrast predictions (CD19/HLA-DR) most;
  perturbing at feature level reaches shifts that input augmentation (N041) cannot synthesise. Expected: +.003 to +.010 GOAL, +.01-.03 on
  CD19/HLA-DR b01 if the hypothesis holds; prior moderate-low (N041 null, and RxRx1 batch effects are far larger than ours).
  Falsifier: ConvNeXt-S, 1 seed, both directions, vs same-seed plain baseline: ~2 x 25 min = ~1 GPU-h (+ the baseline if not cached). Kill if
  weak-4 mean change < +.01 or GOAL < +.003. Build: ~40 lines (feature-stat noise layer + loss); 0.5 day.
I2. Marker-positive balanced sampling (rare-population oversampling) for CD19/CD56/CD123/HLA-DR. SCALE: knob.
  Mechanism: DeepIFC "rarer cell types are predicted well when a balanced data set is used". Sample batches so that B/NK/pDC-like cells (by
  training-label thresholds, source draw only) are ~10-20% of each batch, with per-marker calibration restored by a bias fix on the source
  draw. Why: shared-bias on dim markers = poorly estimated rare tails in a shifted draw; positives seen more often gives better ranking
  within the tail. NOT the same as N100 (field balancing) or N041 tail-weight (CD123 +.031, CD19 -.033, so expect a tradeoff).
  Expected: +.003 to +.008 (CD19/CD56 +.02, CD123 risk, cf. N109 CD123 collapse). Falsifier: 1 seed both directions ~1 GPU-h. Build: sampler
  only, 0.25 day.
I3. Per-draw label-reliability ceiling + noise-aware loss (analysis first). SCALE: knob; analysis costs 0 GPU-h.
  Mechanism: BSCCM Appendix S1.5 documents batch-1 CD19 stained at 35% antibody; K028/K043 show FOV-level test-label error. Compute split-half
  (rep0 vs rep1, within-FOV) reliability per target and draw, report disattenuated r = r / sqrt(reliability_label). If CD19/HLA-DR disattenuated
  r is >= .6, bias is model-side and I1/I2 are worth continuing; if ~.45, dim markers sit at the label ceiling and the .70 bar must be re-scoped
  (diagnosis option b). Optional follow-up: heteroscedastic/Student-t loss weighting by per-FOV label reliability for the draw-1-trained
  direction (the one that is .017 lower). Expected GOAL gain: 0 for analysis; +.002 for noise-aware loss. Falsifier: n113 CSVs already hold the
  per-rep numbers; <1 CPU-h. Build: 0.25 day.
I4. Slide-as-environment risk equalisation (V-REx / GroupDRO across source slides, on per-target residual mean). SCALE: knob.
  Mechanism: slide-to-slide intensity variation inside each draw (Appendix S1.5) is the only real batch variation inside the source, so
  penalise variance of per-slide per-target mean residual. Why: attacks the "per-FOV offset" shape of the bias. Overlap warning: N060-N065
  (per-FOV offset head) and N100 (field balancing) are refuted; expect low value (<= +.003). Falsifier: 1 seed both directions ~1 GPU-h.
  Rank last; only if I1 shows signal.

Do not propose: AdaBN/BEN/transductive stat matching (banned), external donors (no external LED-array data exists in what we found),
more input-space nuisance aug (N041, N042), bigger/ensembled encoders.
