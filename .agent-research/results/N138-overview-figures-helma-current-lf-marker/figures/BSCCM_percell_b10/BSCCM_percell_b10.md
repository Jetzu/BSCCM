# E12 correlations span 0.38 for CD19 to 0.91 for CD16 on test draw 0

Figure folder: paper version `BSCCM_percell_b10_paper.png` + `BSCCM_percell_b10_paper.svg` (US Letter, 8.5 × 3.5433 in, 3840 × 1600 px, panel letters drawn); slide version `BSCCM_percell_b10_slide.png` + `BSCCM_percell_b10_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_percell_b10.json`. Generated 2026-12-11T13:22:31; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (224 words, limit 300)

**Fig. 3a | E12 correlations span 0.38 for CD19 to 0.91 for CD16 on test draw 0.** **a**, Measured and predicted CD16 in test draw 0. Pearson correlation r = 0.91 (two-sided P < 0.0001; n = 1,006 cells). The dashed line marks equal measured and predicted values. All cells lie within the axis range. All panels share a logarithmic colour scale showing cells per hexagonal bin. Axes span the 0.2nd to 99.8th percentiles of each marker's measured and predicted values over both directions, so measured and predicted axes differ in range. P values are nominal two-sided Pearson tests. Cells may share imaging fields. E12 (2026-12-08) is shown because E14-wcls0 per-cell predictions reside on the other cluster. E12 b01 members used auxiliary class-loss weight 0.5. The largest b01 correlation difference from E14-wcls0 is 0.034 (CD19, 0.367 versus 0.401). **b**, Measured and predicted HLA-DR in test draw 0. Pearson correlation r = 0.52 (two-sided P < 0.0001; n = 2,274 cells). The dashed line marks equal measured and predicted values. 9 cells beyond the axis range are drawn in the edge bins. **c**, Measured and predicted CD19 in test draw 0. Pearson correlation r = 0.38 (two-sided P < 0.0001; n = 1,299 cells). The dashed line marks equal measured and predicted values. 7 cells beyond the axis range are drawn in the edge bins.

## Scientific claim

CD16 has the highest and CD19 the lowest E12 Pearson correlation on test draw 0.

## How the data were obtained

Cells have a finite measured v10 label and the corresponding observed target mask. N085 members() and N110 pair() provide the E8, ConvNeXt-B and ConvNeXt-L parts of E12. The definition blocks were reused without running either scoring script's output or bootstrap code. Each component's eval_preds.npz G rows matched the eligible draw and split exactly. The scorer's equal member weights and v10 common-11 calculation were reproduced and checked against n110_scores_interim.csv and the preregistered B400-failure composition.

## Parameters

| parameter | value |
|---|---|
| E12 legacy common-11 Pearson r | 0.70083686 |
| evaluation | b10, source draw 1, test draw 0, split 2 |
| predictions | E12 as of 2026-12-08, 12 members. E14-wcls0 per-cell predictions reside on the other cluster. |
| measurement | /hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz, Y and mask, v10 marker-specific asinh intensity units |
| density | Matplotlib hexbin, gridsize 31, bins with at least one cell |
| colour scale | Shared logarithmic raw count scale, from one cell to the largest bin count across the three panels |
| limits | Per marker, measured (x) and predicted (y) axes each span the 0.2nd to 99.8th percentile over both directions, with 4% margins; cells beyond are clipped into the edge bins |

Recorded automatically: canvas paper 8.5 × 3.5433 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – hexagonal-bin density plot

**Reading the panel.** Measured and predicted CD16 in test draw 0. Pearson correlation r = 0.91 (two-sided P < 0.0001; n = 1,006 cells). The dashed line marks equal measured and predicted values. All cells lie within the axis range. All panels share a logarithmic colour scale showing cells per hexagonal bin. Axes span the 0.2nd to 99.8th percentiles of each marker's measured and predicted values over both directions, so measured and predicted axes differ in range. P values are nominal two-sided Pearson tests. Cells may share imaging fields. E12 (2026-12-08) is shown because E14-wcls0 per-cell predictions reside on the other cluster. E12 b01 members used auxiliary class-loss weight 0.5. The largest b01 correlation difference from E14-wcls0 is 0.034 (CD19, 0.367 versus 0.401).

**Why this plot.** Binned density retains overlapping observations and the agreement diagonal reveals prediction compression.

**Axes.** x: Measured CD16 (v10); y: Predicted (test draw 0).

| correlation | coefficient | p (two-sided) | n |
|---|---|---|---|
| pearson | 0.913 | 0 | 1,006 |

Printed on the panel: “Pearson r = 0.91; p < 0.0001; n = 1,006”.

### Panel b – hexagonal-bin density plot

**Reading the panel.** Measured and predicted HLA-DR in test draw 0. Pearson correlation r = 0.52 (two-sided P < 0.0001; n = 2,274 cells). The dashed line marks equal measured and predicted values. 9 cells beyond the axis range are drawn in the edge bins.

**Why this plot.** Binned density retains overlapping observations and the agreement diagonal reveals prediction compression.

**Axes.** x: Measured HLA-DR (v10); y: –.

| correlation | coefficient | p (two-sided) | n |
|---|---|---|---|
| pearson | 0.523 | 8.7e-160 | 2,274 |

Printed on the panel: “Pearson r = 0.52; p < 0.0001; n = 2,274”.

### Panel c – hexagonal-bin density plot

**Reading the panel.** Measured and predicted CD19 in test draw 0. Pearson correlation r = 0.38 (two-sided P < 0.0001; n = 1,299 cells). The dashed line marks equal measured and predicted values. 7 cells beyond the axis range are drawn in the edge bins.

**Why this plot.** Binned density retains overlapping observations and the agreement diagonal reveals prediction compression.

**Axes.** x: Measured CD19 (v10); y: –.

| correlation | coefficient | p (two-sided) | n |
|---|---|---|---|
| pearson | 0.377 | 3e-45 | 1,299 |

Printed on the panel: “Pearson r = 0.38; p < 0.0001; n = 1,299”.

## Arrangement of the panels

The panels show the highest agreement (CD16), low agreement (HLA-DR) and the lowest agreement (CD19). The measured and predicted axis limits for each marker match between the two figures.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
