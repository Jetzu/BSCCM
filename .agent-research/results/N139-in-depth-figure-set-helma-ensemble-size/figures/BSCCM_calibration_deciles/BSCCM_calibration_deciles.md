# Top-decile CD19 residual intervals span zero in both test draws

Figure folder: paper version `BSCCM_calibration_deciles_paper.png` + `BSCCM_calibration_deciles_paper.svg` (US Letter, 8.5 × 3.3071 in, 3840 × 1494 px, panel letters drawn); slide version `BSCCM_calibration_deciles_slide.png` + `BSCCM_calibration_deciles_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_calibration_deciles.json`. Generated 2026-12-11T14:10:56; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (141 words, limit 300)

**Fig. S9 | Top-decile CD19 residual intervals span zero in both test draws.** **a**, CD16. Rings show the mean measured and predicted values in each predicted decile. The dashed line shows equality. In all panels, vertical whiskers are 95% percentile bootstrap intervals for the mean measured value. Each of 1,000 resamples draws fields within the bin, keeping cells from the same field together. The bins contain 72–342 labelled cells across 42–230 fields each. **b**, HLA-DR. Bin means and the identity line share an equal aspect ratio. **c**, CD19. In the highest predicted decile, the mean paired residual (prediction minus measurement) is +0.14 v10 units in draw 0 (97 fields, residual 95% interval -0.020 to 0.292) and -0.07 in draw 1 (45 fields, -0.221 to 0.054). These residual intervals use the same field draws and are reported separately from the measured-mean whiskers.

## Scientific claim

Top-decile CD19 residual intervals span zero in both test draws.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. Within each marker and direction, empirical prediction quantiles defined ten bins. Tied predictions stayed together and empty bins would be omitted. Within each bin, bootstrap replicates resampled as many fields as originally observed, with replacement. Bin membership was held fixed. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| markers | ('CD16', 'HLA-DR', 'CD19') |
| bins | 10 predicted quantile bins per marker and direction |
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |
| dashed line | Equality in v10 marker-specific asinh intensity units |
| intervals | 1,000 within-bin field resamples per estimate, percentile 95% intervals, seed 139 |

Recorded automatically: canvas paper 8.5 × 3.3071 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – line / curve plot

**Reading the panel.** CD16. Rings show the mean measured and predicted values in each predicted decile. The dashed line shows equality. In all panels, vertical whiskers are 95% percentile bootstrap intervals for the mean measured value. Each of 1,000 resamples draws fields within the bin, keeping cells from the same field together. The bins contain 72–342 labelled cells across 42–230 fields each.

**Why this plot.** A decile curve exposes response across prediction levels. A fitted straight line would obscure changes in calibration.

**Axes.** x: Predicted CD16 (v10); y: Measured mean (v10).

| series | points | colour |
|---|---|---|
| Test draw 0 | 10 | #3A6C9E |
| Test draw 1 | 10 | #55BDB2 |

### Panel b – line / curve plot

**Reading the panel.** HLA-DR. Bin means and the identity line share an equal aspect ratio.

**Why this plot.** Putting the bin means on the original scale preserves directional shifts and deviations from equality.

**Axes.** x: Predicted HLA-DR (v10); y: –.

| series | points | colour |
|---|---|---|
| Test draw 0 | 10 | #3A6C9E |
| Test draw 1 | 10 | #55BDB2 |

### Panel c – line / curve plot

**Reading the panel.** CD19. In the highest predicted decile, the mean paired residual (prediction minus measurement) is +0.14 v10 units in draw 0 (97 fields, residual 95% interval -0.020 to 0.292) and -0.07 in draw 1 (45 fields, -0.221 to 0.054). These residual intervals use the same field draws and are reported separately from the measured-mean whiskers.

**Why this plot.** The decile plot keeps the upper tail visible while pooling enough observations to report bin averages.

**Axes.** x: Predicted CD19 (v10); y: –.

| series | points | colour |
|---|---|---|
| Test draw 0 | 10 | #3A6C9E |
| Test draw 1 | 10 | #55BDB2 |

## Arrangement of the panels

The selected markers match N138’s per-cell density plots and use the same calibration encoding.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
