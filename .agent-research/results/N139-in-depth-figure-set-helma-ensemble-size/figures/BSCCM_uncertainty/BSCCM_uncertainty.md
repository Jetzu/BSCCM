# CD123 has the widest correlation interval and HLA-DR the largest absolute mean residual

Figure folder: paper version `BSCCM_uncertainty_paper.png` + `BSCCM_uncertainty_paper.svg` (US Letter, 8.5 × 5.2756 in, 3840 × 2383 px, panel letters drawn); slide version `BSCCM_uncertainty_slide.png` + `BSCCM_uncertainty_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_uncertainty.json`. Generated 2026-12-11T14:10:55; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (152 words, limit 300)

**Fig. S7 | CD123 has the widest correlation interval and HLA-DR the largest absolute mean residual.** **a**, Bars show E12 Pearson correlation over labelled test cells. Whiskers show field-bootstrap 95% intervals. Each resample draws 82–396 fields, depending on marker and draw. The median is 6 labelled cells per field across marker and draw pairs (3–10 for individual pairs). In draw 0, the interval spans 0.30–0.82 for CD123 (n = 1,820 cells) and 0.90–0.93 for CD16 (n = 1,006 cells). For both panels, fields are resampled within the single labelled slide per marker and draw. The intervals therefore exclude slide-to-slide and batch variation. **b**, Bars show mean prediction minus measurement in marker-specific v10 asinh intensity units. Whiskers are field-bootstrap 95% intervals. The dashed line marks zero residual. The largest absolute mean residual is +0.18 for HLA-DR in test draw 0. Each bar uses n = 629–3,418 labelled cells, depending on marker and draw.

## Scientific claim

CD123 has the widest correlation interval and HLA-DR the largest absolute mean residual.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. Fields were keyed by slide and field IDs. Each replicate sampled as many fields as originally observed, with replacement. Each sampled field contributed all its labelled cells each time it was drawn. Correlation and the cell-weighted mean residual used the same field draws. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| bootstrap | 1,000 resamples per direction and marker, percentile 95% intervals, seed 139 |
| field eligibility | At least one finite labelled cell for the marker |
| residual sign | Prediction minus measurement, positive denotes overprediction |
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |

Recorded automatically: canvas paper 8.5 × 5.2756 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** Bars show E12 Pearson correlation over labelled test cells. Whiskers show field-bootstrap 95% intervals. Each resample draws 82–396 fields, depending on marker and draw. The median is 6 labelled cells per field across marker and draw pairs (3–10 for individual pairs). In draw 0, the interval spans 0.30–0.82 for CD123 (n = 1,820 cells) and 0.90–0.93 for CD16 (n = 1,006 cells). For both panels, fields are resampled within the single labelled slide per marker and draw. The intervals therefore exclude slide-to-slide and batch variation.

**Why this plot.** Directional bars and field-bootstrap intervals preserve asymmetric uncertainty by marker.

**Axes.** x: –; y: Pearson r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Test draw 0 | 1 | 0.732 | n.a. | 0.732 | #3A6C9E |
| CD45 · Test draw 1 | 1 | 0.83 | n.a. | 0.83 | #55BDB2 |
| CD123 · Test draw 0 | 1 | 0.629 | n.a. | 0.629 | #3A6C9E |
| CD123 · Test draw 1 | 1 | 0.622 | n.a. | 0.622 | #55BDB2 |
| CD19 · Test draw 0 | 1 | 0.377 | n.a. | 0.377 | #3A6C9E |
| CD19 · Test draw 1 | 1 | 0.367 | n.a. | 0.367 | #55BDB2 |
| CD56 · Test draw 0 | 1 | 0.495 | n.a. | 0.495 | #3A6C9E |
| CD56 · Test draw 1 | 1 | 0.585 | n.a. | 0.585 | #55BDB2 |
| CD14 · Test draw 0 | 1 | 0.852 | n.a. | 0.852 | #3A6C9E |
| CD14 · Test draw 1 | 1 | 0.834 | n.a. | 0.834 | #55BDB2 |
| CD16 · Test draw 0 | 1 | 0.913 | n.a. | 0.913 | #3A6C9E |
| CD16 · Test draw 1 | 1 | 0.894 | n.a. | 0.894 | #55BDB2 |
| HLA-DR · Test draw 0 | 1 | 0.523 | n.a. | 0.523 | #3A6C9E |
| HLA-DR · Test draw 1 | 1 | 0.451 | n.a. | 0.451 | #55BDB2 |
| CD3 · Test draw 0 | 1 | 0.818 | n.a. | 0.818 | #3A6C9E |
| CD3 · Test draw 1 | 1 | 0.772 | n.a. | 0.772 | #55BDB2 |

No significance test shown: Each bar is one ensemble correlation. Whiskers use field-bootstrap percentile intervals.

### Panel b – bar chart (mean, error bar, individual values)

**Reading the panel.** Bars show mean prediction minus measurement in marker-specific v10 asinh intensity units. Whiskers are field-bootstrap 95% intervals. The dashed line marks zero residual. The largest absolute mean residual is +0.18 for HLA-DR in test draw 0. Each bar uses n = 629–3,418 labelled cells, depending on marker and draw.

**Why this plot.** Grouped bars show both bias and interval endpoints for each marker and draw. A slide-by-marker heatmap would be sparse.

**Axes.** x: –; y: Mean residual (v10 units).

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Test draw 0 | 1 | 0.0155 | n.a. | 0.0155 | #3A6C9E |
| CD45 · Test draw 1 | 1 | 0.0537 | n.a. | 0.0537 | #55BDB2 |
| CD123 · Test draw 0 | 1 | 0.0243 | n.a. | 0.0243 | #3A6C9E |
| CD123 · Test draw 1 | 1 | -0.0208 | n.a. | -0.0208 | #55BDB2 |
| CD19 · Test draw 0 | 1 | 0.0392 | n.a. | 0.0392 | #3A6C9E |
| CD19 · Test draw 1 | 1 | -0.045 | n.a. | -0.045 | #55BDB2 |
| CD56 · Test draw 0 | 1 | -0.0153 | n.a. | -0.0153 | #3A6C9E |
| CD56 · Test draw 1 | 1 | 0.0585 | n.a. | 0.0585 | #55BDB2 |
| CD14 · Test draw 0 | 1 | 0.0926 | n.a. | 0.0926 | #3A6C9E |
| CD14 · Test draw 1 | 1 | -0.153 | n.a. | -0.153 | #55BDB2 |
| CD16 · Test draw 0 | 1 | -0.148 | n.a. | -0.148 | #3A6C9E |
| CD16 · Test draw 1 | 1 | 0.135 | n.a. | 0.135 | #55BDB2 |
| HLA-DR · Test draw 0 | 1 | 0.178 | n.a. | 0.178 | #3A6C9E |
| HLA-DR · Test draw 1 | 1 | -0.111 | n.a. | -0.111 | #55BDB2 |
| CD3 · Test draw 0 | 1 | -0.0908 | n.a. | -0.0908 | #3A6C9E |
| CD3 · Test draw 1 | 1 | -0.0153 | n.a. | -0.0153 | #55BDB2 |

No significance test shown: Each bar is one ensemble mean residual. Whiskers use field-bootstrap percentile intervals.

## Arrangement of the panels

Correlation measures agreement in variation. The residual panel shows signed bias for the same cells.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
