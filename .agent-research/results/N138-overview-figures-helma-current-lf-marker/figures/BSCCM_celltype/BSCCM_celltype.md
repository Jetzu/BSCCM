# Coarse gate classification reaches 94.6% accuracy on held-out fields in draw 0

Figure folder: paper version `BSCCM_celltype_paper.png` + `BSCCM_celltype_paper.svg` (US Letter, 8.5 × 6.0236 in, 3840 × 2721 px, panel letters drawn); slide version `BSCCM_celltype_slide.png` + `BSCCM_celltype_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_celltype.json`. Generated 2026-12-11T13:22:30; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (248 words, limit 300)

**Fig. 5 | Coarse gate classification reaches 94.6% accuracy on held-out fields in draw 0.** **a**, Row-normalised confusion matrix for n = 1,091 held-out draw-0 cells in n106_ref_fov_s0. Raw counts in predicted column order are lymphocyte (352, 2, 17), granulocyte (5, 537, 2), monocyte (32, 1, 143). Predicting the majority class (granulocyte) for every cell yields 544/1,091 correct (49.9%). N106 fine-tunes on both draws. CD16, CD45 and CD3 fluorescence define the author gates, which occur only on the draw-0 pooled-antibody slide. **b**, Recall for ten author fluorescence gates using n = 1,181 draw-0 cells per run. Bars give means over the two N106 seeds, and rings give individual runs. The dashed line marks uniform chance recall of 0.10. In plotted order, gate sample sizes are n = 371, 398, 45, 101, 19, 62, 9, 8, 149, 19 in each run. **c**, Mean AUROC across b10 (test draw 0) and b01 (test draw 1) for E8 marker regression and source-trained classification heads. A measured single-marker threshold defines each lineage proxy on its own slide. The two slide-control columns apply each score to all evaluated cells on the corresponding pair of slides. For T versus B, regression yields 0.95 in b10 and 0.70 in b01, and heads yield 0.95 and 0.64, respectively. Each b01 pair involving B cells has 10 CD19-positive cells and receives equal weight with b10. Slide-control AUROCs range from 0.37 to 0.63. Values below 0.50 indicate that the score orders the slides opposite to the lineage pair.

## Scientific claim

The N106 seed-0 model reaches 94.6% accuracy on three coarse gates, and the two N106 seeds average 42.4% balanced accuracy on the ten fluorescence gates. E8 T-versus-B separation gives AUROC 0.95 on test draw 0 and 0.70 on test draw 1.

## How the data were obtained

N106 seed 0 is the pre-specified full-budget v10 reference for the confusion matrix. Both archived seeds of the same ResNet-50, masked MSE and auxiliary cross-entropy recipe form the recall cohort. Seed is the only recipe difference. Fine-tuning used split-0 cells from both draws, and all gated evaluation cells are from draw 0 split 2. G and C3 in eval_preds.npz were joined to targets_v5cx_v10.npz, with train/evaluation separation checked by slide and field of view. Fine-gate recall comes from result.json. Cell-level predictions were saved for the coarse head only. In the across-draw assessment, the N097 scorer subtracts paired E8 marker z scores. N098 fits class-balanced logistic heads on frozen E8 constituent features with source-slide positives and negatives, standardises test logits before averaging and contrasts them by pair. The N098 regression scores and slide controls match the N097 direction-level archive. The symmetric AUROC matrix remains available in celltype_lineage_matrix.csv.

## Parameters

| parameter | value |
|---|---|
| reference run | n106_ref_fov_s0 |
| recall runs | ['n106_ref_fov_s0', 'n106_ref_fov_s1'] |
| gate labels by draw | Draw 0 pooled-antibody slide, 9,432 coarse labels and 10,137 fine labels. Draw 1, zero for both. |
| confusion counts | Predicted class order lymphocyte, granulocyte, monocyte. lymphocyte (352, 2, 17), granulocyte (5, 537, 2), monocyte (32, 1, 143). |
| recall sample sizes | In gate order, n = 371, 398, 45, 101, 19, 62, 9, 8, 149, 19 in each run. |
| chance reference | Uniform prediction across ten gates, recall = 0.10. |
| held-out directions | b10 trains on draw 1 and tests draw 0. b01 trains on draw 0 and tests draw 1. |
| lineage benchmark | E8. Positive subsets are defined by the measured single-antibody marker using a Gaussian-mixture valley with a robust floor for rare-positive markers. |
| head recipe | N098 fit() and run_logits(), source-only class-balanced logistic heads with C = 0.001. |
| lineage abbreviations | NK, natural killer. Mono, monocyte. Neutro, neutrophil. Baso/pDC, basophil or plasmacytoid dendritic cell. |
| colour scale in c | Area under the receiver operating characteristic curve (AUROC) from 0.35 to 1.00. |
| T-vs-B sample sizes | b10 n = 89 T and 39 B. b01 n = 692 T and 10 B. |

Recorded automatically: canvas paper 8.5 × 6.0236 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – heatmap with the value in every cell

**Reading the panel.** Row-normalised confusion matrix for n = 1,091 held-out draw-0 cells in n106_ref_fov_s0. Raw counts in predicted column order are lymphocyte (352, 2, 17), granulocyte (5, 537, 2), monocyte (32, 1, 143). Predicting the majority class (granulocyte) for every cell yields 544/1,091 correct (49.9%). N106 fine-tunes on both draws. CD16, CD45 and CD3 fluorescence define the author gates, which occur only on the draw-0 pooled-antibody slide.

**Why this plot.** Row normalisation shows error patterns across classes with unequal cell counts.

**Axes.** x: Predicted class; y: Author gate class.

### Panel b – scatter plot

**Reading the panel.** Recall for ten author fluorescence gates using n = 1,181 draw-0 cells per run. Bars give means over the two N106 seeds, and rings give individual runs. The dashed line marks uniform chance recall of 0.10. In plotted order, gate sample sizes are n = 371, 398, 45, 101, 19, 62, 9, 8, 149, 19 in each run.

**Why this plot.** A common recall scale shows how large differences among gates persist across seeds.

**Axes.** x: Recall; y: –.

### Panel c – heatmap with the value in every cell

**Reading the panel.** Mean AUROC across b10 (test draw 0) and b01 (test draw 1) for E8 marker regression and source-trained classification heads. A measured single-marker threshold defines each lineage proxy on its own slide. The two slide-control columns apply each score to all evaluated cells on the corresponding pair of slides. For T versus B, regression yields 0.95 in b10 and 0.70 in b01, and heads yield 0.95 and 0.64, respectively. Each b01 pair involving B cells has 10 CD19-positive cells and receives equal weight with b10. Slide-control AUROCs range from 0.37 to 0.63. Values below 0.50 indicate that the score orders the slides opposite to the lineage pair.

**Why this plot.** Matched method columns and their slide controls reveal differences specific to each lineage pair.

## Arrangement of the panels

The left column shows coarse and fine author-gate performance on held-out fields in draw 0. The right column shows marker-defined lineage separability on held-out draws.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
