# Median worst-marker correlation rises from 0.314 with one E12 member to 0.366 with five and 0.372 with twelve

Figure folder: paper version `BSCCM_ensemble_size_paper.png` + `BSCCM_ensemble_size_paper.svg` (US Letter, 8.5 × 5.3543 in, 3840 × 2418 px, panel letters drawn); slide version `BSCCM_ensemble_size_slide.png` + `BSCCM_ensemble_size_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_ensemble_size.json`. Generated 2026-12-11T14:10:49; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (148 words, limit 300)

**Fig. S1 | Median worst-marker correlation rises from 0.314 with one E12 member to 0.366 with five and 0.372 with twelve.** **a**, Bars show mean Pearson r across directions and, for single models, across seeds. Rings mark individual scores for the plain models. There are n = 2 seeds each for v9-trained ResNet-50, Cytoland, ConvNeXt-S and ConvNeXt-B and n = 8 for ConvNeXt-L. Seed s.d. is tabulated in the panel description. Each ensemble contributes one estimate. E14-wcls0 uses additional members and a changed class-loss recipe. **b**, Points and whiskers show the median and interquartile range across up to 200 distinct subsets at each size from the archived N085/N110 E12 composition. Worst-marker r changes by 0.006 from five members to the full pool. The interquartile range narrows near twelve as subsets share more members. Only 66, 12 and 1 distinct subsets exist at sizes ten, eleven and twelve, respectively.

## Scientific claim

Median worst-marker correlation rises from 0.314 with one E12 member to 0.366 with five and 0.372 with twelve.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. Unweighted subsets used the same member indices in both directions. N136 supplied the E14-wcls0 marker scores. Single-model predictions were rescored on v10. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |
| subsets | All distinct subsets when at most 200, otherwise 200 sampled uniformly without replacement per k |
| subset seed | 139 |
| size range | 1–12 E12 members |
| score | Average directions per marker first, then take the minimum or mean across eight markers |

Recorded automatically: canvas paper 8.5 × 5.3543 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** Bars show mean Pearson r across directions and, for single models, across seeds. Rings mark individual scores for the plain models. There are n = 2 seeds each for v9-trained ResNet-50, Cytoland, ConvNeXt-S and ConvNeXt-B and n = 8 for ConvNeXt-L. Seed s.d. is tabulated in the panel description. Each ensemble contributes one estimate. E14-wcls0 uses additional members and a changed class-loss recipe.

**Why this plot.** Grouped bars and rings preserve marker-specific performance and seed spread. A single score would conceal weak markers.

**Axes.** x: –; y: Pearson r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · ResNet-50 | 2 | 0.768 | 0.00205 | 0.768 | #767E86 |
| CD45 · Cytoland | 2 | 0.763 | 0.0079 | 0.763 | #55BDB2 |
| CD45 · ConvNeXt-S | 2 | 0.771 | 0.00176 | 0.771 | #A1CA8A |
| CD45 · ConvNeXt-B | 2 | 0.779 | 0.0062 | 0.779 | #CF832F |
| CD45 · ConvNeXt-L | 8 | 0.772 | 0.0023 | 0.772 | #B94A58 |
| CD45 · E12 | 1 | 0.781 | n.a. | 0.781 | #A584D9 |
| CD45 · E14-wcls0 | 1 | 0.785 | n.a. | 0.785 | #3A6C9E |
| CD123 · ResNet-50 | 2 | 0.546 | 0.00912 | 0.546 | #767E86 |
| CD123 · Cytoland | 2 | 0.534 | 0.0487 | 0.534 | #55BDB2 |
| CD123 · ConvNeXt-S | 2 | 0.452 | 0.014 | 0.452 | #A1CA8A |
| CD123 · ConvNeXt-B | 2 | 0.536 | 0.0233 | 0.536 | #CF832F |
| CD123 · ConvNeXt-L | 8 | 0.543 | 0.0246 | 0.547 | #B94A58 |
| CD123 · E12 | 1 | 0.625 | n.a. | 0.625 | #A584D9 |
| CD123 · E14-wcls0 | 1 | 0.645 | n.a. | 0.645 | #3A6C9E |
| CD19 · ResNet-50 | 2 | 0.332 | 0.0267 | 0.332 | #767E86 |
| CD19 · Cytoland | 2 | 0.298 | 0.0211 | 0.298 | #55BDB2 |
| CD19 · ConvNeXt-S | 2 | 0.379 | 0.0208 | 0.379 | #A1CA8A |
| CD19 · ConvNeXt-B | 2 | 0.33 | 0.0225 | 0.33 | #CF832F |
| CD19 · ConvNeXt-L | 8 | 0.391 | 0.0154 | 0.395 | #B94A58 |
| CD19 · E12 | 1 | 0.372 | n.a. | 0.372 | #A584D9 |
| CD19 · E14-wcls0 | 1 | 0.391 | n.a. | 0.391 | #3A6C9E |
| CD56 · ResNet-50 | 2 | 0.506 | 0.00564 | 0.506 | #767E86 |
| CD56 · Cytoland | 2 | 0.507 | 0.0127 | 0.507 | #55BDB2 |
| CD56 · ConvNeXt-S | 2 | 0.508 | 3.67e-05 | 0.508 | #A1CA8A |
| CD56 · ConvNeXt-B | 2 | 0.502 | 0.00139 | 0.502 | #CF832F |
| CD56 · ConvNeXt-L | 8 | 0.496 | 0.00897 | 0.495 | #B94A58 |
| CD56 · E12 | 1 | 0.54 | n.a. | 0.54 | #A584D9 |
| CD56 · E14-wcls0 | 1 | 0.546 | n.a. | 0.546 | #3A6C9E |
| CD14 · ResNet-50 | 2 | 0.832 | 0.000972 | 0.832 | #767E86 |
| CD14 · Cytoland | 2 | 0.829 | 0.000587 | 0.829 | #55BDB2 |
| CD14 · ConvNeXt-S | 2 | 0.831 | 0.000755 | 0.831 | #A1CA8A |
| CD14 · ConvNeXt-B | 2 | 0.829 | 0.000688 | 0.829 | #CF832F |
| CD14 · ConvNeXt-L | 8 | 0.832 | 0.00196 | 0.832 | #B94A58 |
| CD14 · E12 | 1 | 0.843 | n.a. | 0.843 | #A584D9 |
| CD14 · E14-wcls0 | 1 | 0.845 | n.a. | 0.845 | #3A6C9E |
| CD16 · ResNet-50 | 2 | 0.895 | 0.00215 | 0.895 | #767E86 |
| CD16 · Cytoland | 2 | 0.892 | 0.00219 | 0.892 | #55BDB2 |
| CD16 · ConvNeXt-S | 2 | 0.894 | 0.00182 | 0.894 | #A1CA8A |
| CD16 · ConvNeXt-B | 2 | 0.896 | 0.00126 | 0.896 | #CF832F |
| CD16 · ConvNeXt-L | 8 | 0.899 | 0.00156 | 0.898 | #B94A58 |
| CD16 · E12 | 1 | 0.903 | n.a. | 0.903 | #A584D9 |
| CD16 · E14-wcls0 | 1 | 0.905 | n.a. | 0.905 | #3A6C9E |
| HLA-DR · ResNet-50 | 2 | 0.478 | 0.000613 | 0.478 | #767E86 |
| HLA-DR · Cytoland | 2 | 0.461 | 0.000364 | 0.461 | #55BDB2 |
| HLA-DR · ConvNeXt-S | 2 | 0.452 | 0.00268 | 0.452 | #A1CA8A |
| HLA-DR · ConvNeXt-B | 2 | 0.466 | 0.002 | 0.466 | #CF832F |
| HLA-DR · ConvNeXt-L | 8 | 0.457 | 0.00681 | 0.458 | #B94A58 |
| HLA-DR · E12 | 1 | 0.487 | n.a. | 0.487 | #A584D9 |
| HLA-DR · E14-wcls0 | 1 | 0.498 | n.a. | 0.498 | #3A6C9E |
| CD3 · ResNet-50 | 2 | 0.768 | 0.0016 | 0.768 | #767E86 |
| CD3 · Cytoland | 2 | 0.775 | 0.00332 | 0.775 | #55BDB2 |
| CD3 · ConvNeXt-S | 2 | 0.772 | 0.00732 | 0.772 | #A1CA8A |
| CD3 · ConvNeXt-B | 2 | 0.787 | 0.00512 | 0.787 | #CF832F |
| CD3 · ConvNeXt-L | 8 | 0.776 | 0.00602 | 0.775 | #B94A58 |
| CD3 · E12 | 1 | 0.795 | n.a. | 0.795 | #A584D9 |
| CD3 · E14-wcls0 | 1 | 0.798 | n.a. | 0.798 | #3A6C9E |

No significance test shown: The marker-specific ensemble comparison has one estimate per ensemble. The replicated single-family tests use common-11 in Fig. S3.

### Panel b – line / curve plot

**Reading the panel.** Points and whiskers show the median and interquartile range across up to 200 distinct subsets at each size from the archived N085/N110 E12 composition. Worst-marker r changes by 0.006 from five members to the full pool. The interquartile range narrows near twelve as subsets share more members. Only 66, 12 and 1 distinct subsets exist at sizes ten, eleven and twelve, respectively.

**Why this plot.** Subset-size curves preserve the ordering of ensemble sizes. Whiskers identify composition variability without implying a confidence interval.

**Axes.** x: E12 members averaged; y: Pearson r.

| series | points | colour |
|---|---|---|
| Minimum across 8 | 12 | #3A6C9E |
| Mean across 8 | 12 | #55BDB2 |

## Arrangement of the panels

The marker comparison benchmarks individual architectures. The subset curve isolates size within the E12 pool and leaves the incremental contribution of the E14-wcls0 recipe unresolved.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
