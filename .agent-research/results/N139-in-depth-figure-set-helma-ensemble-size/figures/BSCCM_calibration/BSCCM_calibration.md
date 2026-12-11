# E12 predictions have lower variance than measurements for all eight markers in both test draws

Figure folder: paper version `BSCCM_calibration_paper.png` + `BSCCM_calibration_paper.svg` (US Letter, 8.5 × 5.1969 in, 3840 × 2347 px, panel letters drawn); slide version `BSCCM_calibration_slide.png` + `BSCCM_calibration_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_calibration.json`. Generated 2026-12-11T14:10:56; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (81 words, limit 300)

**Fig. S8 | E12 predictions have lower variance than measurements for all eight markers in both test draws.** **a**, Ordinary least-squares slope of predicted on measured marker values over labelled test cells. Slopes span 0.10–0.83, with n = 629–3,418 cells per bar. Each bar is one fitted estimate without s.d. whiskers. The dashed line marks unit slope. **b**, Standard deviation of predictions divided by the standard deviation of measurements. Ratios span 0.28–0.91 across n = 629–3,418 cells per marker and direction.

## Scientific claim

E12 predictions have lower variance than measurements for all eight markers in both test draws.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. Ordinary least squares includes an intercept and uses predictions as the response. The standard-deviation ratio uses the same labelled cells for its numerator and denominator. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |
| units | Both metrics are unitless |
| reference | Dashed line at 1 |

Recorded automatically: canvas paper 8.5 × 5.1969 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** Ordinary least-squares slope of predicted on measured marker values over labelled test cells. Slopes span 0.10–0.83, with n = 629–3,418 cells per bar. Each bar is one fitted estimate without s.d. whiskers. The dashed line marks unit slope.

**Why this plot.** Grouped bars support comparisons of fitted response across directions on a common scale.

**Axes.** x: –; y: OLS slope.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Test draw 0 | 1 | 0.663 | n.a. | 0.663 | #3A6C9E |
| CD45 · Test draw 1 | 1 | 0.617 | n.a. | 0.617 | #55BDB2 |
| CD123 · Test draw 0 | 1 | 0.439 | n.a. | 0.439 | #3A6C9E |
| CD123 · Test draw 1 | 1 | 0.249 | n.a. | 0.249 | #55BDB2 |
| CD19 · Test draw 0 | 1 | 0.193 | n.a. | 0.193 | #3A6C9E |
| CD19 · Test draw 1 | 1 | 0.103 | n.a. | 0.103 | #55BDB2 |
| CD56 · Test draw 0 | 1 | 0.258 | n.a. | 0.258 | #3A6C9E |
| CD56 · Test draw 1 | 1 | 0.408 | n.a. | 0.408 | #55BDB2 |
| CD14 · Test draw 0 | 1 | 0.768 | n.a. | 0.768 | #3A6C9E |
| CD14 · Test draw 1 | 1 | 0.63 | n.a. | 0.63 | #55BDB2 |
| CD16 · Test draw 0 | 1 | 0.833 | n.a. | 0.833 | #3A6C9E |
| CD16 · Test draw 1 | 1 | 0.782 | n.a. | 0.782 | #55BDB2 |
| HLA-DR · Test draw 0 | 1 | 0.308 | n.a. | 0.308 | #3A6C9E |
| HLA-DR · Test draw 1 | 1 | 0.258 | n.a. | 0.258 | #55BDB2 |
| CD3 · Test draw 0 | 1 | 0.631 | n.a. | 0.631 | #3A6C9E |
| CD3 · Test draw 1 | 1 | 0.571 | n.a. | 0.571 | #55BDB2 |

No significance test shown: There is one fitted summary per marker and direction.

### Panel b – bar chart (mean, error bar, individual values)

**Reading the panel.** Standard deviation of predictions divided by the standard deviation of measurements. Ratios span 0.28–0.91 across n = 629–3,418 cells per marker and direction.

**Why this plot.** A slope also depends on correlation. The paired scale ratio directly measures the spread of predictions.

**Axes.** x: –; y: Predicted / measured s.d..

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Test draw 0 | 1 | 0.905 | n.a. | 0.905 | #3A6C9E |
| CD45 · Test draw 1 | 1 | 0.744 | n.a. | 0.744 | #55BDB2 |
| CD123 · Test draw 0 | 1 | 0.698 | n.a. | 0.698 | #3A6C9E |
| CD123 · Test draw 1 | 1 | 0.4 | n.a. | 0.4 | #55BDB2 |
| CD19 · Test draw 0 | 1 | 0.513 | n.a. | 0.513 | #3A6C9E |
| CD19 · Test draw 1 | 1 | 0.28 | n.a. | 0.28 | #55BDB2 |
| CD56 · Test draw 0 | 1 | 0.522 | n.a. | 0.522 | #3A6C9E |
| CD56 · Test draw 1 | 1 | 0.697 | n.a. | 0.697 | #55BDB2 |
| CD14 · Test draw 0 | 1 | 0.901 | n.a. | 0.901 | #3A6C9E |
| CD14 · Test draw 1 | 1 | 0.755 | n.a. | 0.755 | #55BDB2 |
| CD16 · Test draw 0 | 1 | 0.913 | n.a. | 0.913 | #3A6C9E |
| CD16 · Test draw 1 | 1 | 0.875 | n.a. | 0.875 | #55BDB2 |
| HLA-DR · Test draw 0 | 1 | 0.589 | n.a. | 0.589 | #3A6C9E |
| HLA-DR · Test draw 1 | 1 | 0.573 | n.a. | 0.573 | #55BDB2 |
| CD3 · Test draw 0 | 1 | 0.771 | n.a. | 0.771 | #3A6C9E |
| CD3 · Test draw 1 | 1 | 0.739 | n.a. | 0.739 | #55BDB2 |

No significance test shown: There is one fitted summary per marker and direction.

## Arrangement of the panels

Slope quantifies the fitted response to measured values. The spread ratio quantifies compression independently of a regression fit.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
