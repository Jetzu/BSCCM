# ConvNeXt-L reaches mean common-11 correlation 0.678, compared with 0.655 for the highest-scoring ViT

Figure folder: paper version `BSCCM_encoders_paper.png` + `BSCCM_encoders_paper.svg` (US Letter, 8.5 × 6.063 in, 3840 × 2739 px, panel letters drawn); slide version `BSCCM_encoders_slide.png` + `BSCCM_encoders_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_encoders.json`. Generated 2026-12-11T14:10:52; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (149 words, limit 300)

**Fig. S3 | ConvNeXt-L reaches mean common-11 correlation 0.678, compared with 0.655 for the highest-scoring ViT.** **a**, CNN models. Bars show seed means with s.d. whiskers and one ring per seed. ResNet-50, Cytoland, ConvNeXt-S and ConvNeXt-B each have n = 2 seeds and ConvNeXt-L has n = 8. Symbols compare each family with SSL ResNet-50 using two-sided Welch tests with Holm correction within the panel. Few seeds limit inference. Significance thresholds are *P < 0.05, **P < 0.01, ***P < 0.001 and ****P < 0.0001. The symbol ns denotes P ≥ 0.05. **b**, Vision transformers (ViTs). Bars show means, s.d. whiskers where defined and one ring per seed. Each ViT has n = 1 seed. The SSL ResNet-50 reference has n = 2 seeds. **c**, Pearson r for each single marker, averaged over both directions and the available seeds. The heatmap uses held-out predictions of all eight encoder families.

## Scientific claim

ConvNeXt-L reaches mean common-11 correlation 0.678, compared with 0.655 for the highest-scoring ViT.

## How the data were obtained

Archived N053, N103, N108 and N110–N112 single-model scores were verified against the Helma predictions. V10 predictions were scored on masked values with verified global test row IDs. Comparisons across projects include training-recipe differences. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| reference | V10 SSL ResNet-50, seeds 0 and 1 |
| metric | Legacy v10 common-11 means eight single markers and three group readouts |
| heatmap | Unweighted directions and seeds |
| test | Two-sided Welch t test with Holm correction within each panel where estimable |

Recorded automatically: canvas paper 8.5 × 6.063 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe); tests: Welch’s t-test (two-sided; Holm adjustment within each panel).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** CNN models. Bars show seed means with s.d. whiskers and one ring per seed. ResNet-50, Cytoland, ConvNeXt-S and ConvNeXt-B each have n = 2 seeds and ConvNeXt-L has n = 8. Symbols compare each family with SSL ResNet-50 using two-sided Welch tests with Holm correction within the panel. Few seeds limit inference. Significance thresholds are *P < 0.05, **P < 0.01, ***P < 0.001 and ****P < 0.0001. The symbol ns denotes P ≥ 0.05.

**Why this plot.** Bars and rings display the supported seed counts and their spread. Ranking only the means would obscure this.

**Axes.** x: –; y: Common-11 Pearson r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| ResNet-50 | 2 | 0.671 | 0.00333 | 0.671 | #767E86 |
| Cytoland | 2 | 0.666 | 0.00159 | 0.666 | #55BDB2 |
| ConvNeXt-S | 2 | 0.669 | 0.00176 | 0.669 | #A1CA8A |
| ConvNeXt-B | 2 | 0.674 | 0.00429 | 0.674 | #CF832F |
| ConvNeXt-L | 8 | 0.678 | 0.00365 | 0.678 | #B94A58 |

Statistics shown in the figure (two-sided, Holm-adjusted within the panel):

| comparison (reference first) | test | n | p | p (Holm) | mark | effect size (second minus first) |
|---|---|---|---|---|---|---|
| ResNet-50 vs Cytoland | Welch t-test | 2/2 | 0.265 | 0.795 | ns | Hedges g = -1.01 |
| ResNet-50 vs ConvNeXt-S | Welch t-test | 2/2 | 0.608 | 0.878 | ns | Hedges g = -0.362 |
| ResNet-50 vs ConvNeXt-B | Welch t-test | 2/2 | 0.439 | 0.878 | ns | Hedges g = 0.555 |
| ResNet-50 vs ConvNeXt-L | Welch t-test | 2/8 | 0.123 | 0.491 | ns | Hedges g = 1.96 |

### Panel b – bar chart (mean, error bar, individual values)

**Reading the panel.** Vision transformers (ViTs). Bars show means, s.d. whiskers where defined and one ring per seed. Each ViT has n = 1 seed. The SSL ResNet-50 reference has n = 2 seeds.

**Why this plot.** A separate panel keeps model names readable and shares the CNN panel’s reference and vertical scale.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| ResNet-50 | 2 | 0.671 | 0.00333 | 0.671 | #767E86 |
| DinoBloom-B | 1 | 0.655 | n.a. | 0.655 | #3A6C9E |
| DINOv3-B | 1 | 0.651 | n.a. | 0.651 | #3A6C9E |
| DINOv3-S | 1 | 0.649 | n.a. | 0.649 | #3A6C9E |

No significance test shown: Each ViT has only one seed, so a comparison to the two-seed reference is untestable.

### Panel c – heatmap with the value in every cell

**Reading the panel.** Pearson r for each single marker, averaged over both directions and the available seeds. The heatmap uses held-out predictions of all eight encoder families.

**Why this plot.** A marker-by-family matrix exposes differences obscured by the common-11 ranking.

## Arrangement of the panels

The two aggregate panels compare architecture groups on the same legacy metric. Marker scores identify which targets underlie the aggregate performance.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
