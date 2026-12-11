# Training label count has Spearman ρ = 0.09 across markers, while the label-fraction run improves with more labels

Figure folder: paper version `BSCCM_labels_paper.png` + `BSCCM_labels_paper.svg` (US Letter, 8.5 × 3.5039 in, 3840 × 1582 px, panel letters drawn); slide version `BSCCM_labels_slide.png` + `BSCCM_labels_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_labels.json`. Generated 2026-12-11T14:10:57; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (163 words, limit 300)

**Fig. S10 | Training label count has Spearman ρ = 0.09 across markers, while the label-fraction run improves with more labels.** **a**, Each point is a marker and direction. The x axis is logarithmic and counts labels in the source draw. Spearman ρ = 0.09, nominal two-sided P = 0.737, n = 16. Points share markers and draw directions, so the association is descriptive. **b**, Label-fraction series on the legacy v5 metric. Each point averages two directions over 11 common targets or the four prespecified weak single markers. Each fraction uses one recipe per direction. **c**, Legacy v10 common-11 scores for control and pseudo-label student. Bars are means, rings denote the two matched seeds and whiskers denote s.d. The mean paired gain is 0.010. A two-sided paired t test used n = 2 seed pairs and a single unadjusted comparison. Significance thresholds are *P < 0.05, **P < 0.01, ***P < 0.001 and ****P < 0.0001. The symbol ns denotes P ≥ 0.05.

## Scientific claim

Training label count has Spearman ρ = 0.09 across markers, while the label-fraction run improves with more labels.

## How the data were obtained

N138 supplied source-draw label counts and N136 supplied E14-wcls0 directional marker correlations. N040 reported the label fraction intervention on v5 labels. N099 and N108 reported the v10 ResNet-50 pseudo-label comparison. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| observational sample | 8 single markers × 2 directions |
| fraction series | 25%, 50%, 100% in N040 |
| weak markers | CD19, CD56, CD123 and HLA-DR |
| student comparison | N099/N108, paired ResNet-50 seeds 0 and 1 |

Recorded automatically: canvas paper 8.5 × 3.5039 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe); tests: paired t-test (two-sided; Holm adjustment within each panel).

## Panels

### Panel a – scatter plot

**Reading the panel.** Each point is a marker and direction. The x axis is logarithmic and counts labels in the source draw. Spearman ρ = 0.09, nominal two-sided P = 0.737, n = 16. Points share markers and draw directions, so the association is descriptive.

**Why this plot.** A logarithmic scatter preserves the observed label-count range. Grouping by abundance would conceal individual markers.

**Axes.** x: Training labels; y: E14-wcls0 Pearson r.

| series | points | colour |
|---|---|---|
| None | 16 | #000000 |

| correlation | coefficient | p (two-sided) | n |
|---|---|---|---|
| spearman | 0.0912 | 0.737 | 16 |

Printed on the panel: “Spearman ρ = 0.09; p = 0.74; n = 16”.

### Panel b – line / curve plot

**Reading the panel.** Label-fraction series on the legacy v5 metric. Each point averages two directions over 11 common targets or the four prespecified weak single markers. Each fraction uses one recipe per direction.

**Why this plot.** Connected fraction means show changes across ordered training budgets. Standalone bars would obscure the increments.

**Axes.** x: Training labels (%); y: Legacy v5 Pearson r.

| series | points | colour |
|---|---|---|
| Common-11 | 3 | #3A6C9E |
| Four weak markers | 3 | #55BDB2 |

### Panel c – bar chart (mean, error bar, individual values)

**Reading the panel.** Legacy v10 common-11 scores for control and pseudo-label student. Bars are means, rings denote the two matched seeds and whiskers denote s.d. The mean paired gain is 0.010. A two-sided paired t test used n = 2 seed pairs and a single unadjusted comparison. Significance thresholds are *P < 0.05, **P < 0.01, ***P < 0.001 and ****P < 0.0001. The symbol ns denotes P ≥ 0.05.

**Why this plot.** Bars with rings show the two scores per group. A distribution summary would imply more seed replication.

**Axes.** x: –; y: Legacy v10 common-11 r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| Control | 2 | 0.671 | 0.00333 | 0.671 | #767E86 |
| Student | 2 | 0.68 | 0.00162 | 0.68 | #3A6C9E |

Statistics shown in the figure (two-sided, Holm-adjusted within the panel):

| comparison (reference first) | test | n | p | p (Holm) | mark | effect size (second minus first) |
|---|---|---|---|---|---|---|
| Control vs Student | paired t-test | 2/2 | 0.0779 | 0.0779 | ns | Cohen d_z = 5.75 |

## Arrangement of the panels

The panels distinguish cross-marker association, an intervention on the number of labels, and reuse of unlabelled training cells.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
