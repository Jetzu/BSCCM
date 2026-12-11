# CD19 has the lowest held-out correlation in every ensemble shown

Figure folder: paper version `BSCCM_per_marker_paper.png` + `BSCCM_per_marker_paper.svg` (US Letter, 8.5 × 5.3543 in, 3840 × 2418 px, panel letters drawn); slide version `BSCCM_per_marker_slide.png` + `BSCCM_per_marker_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_per_marker.json`. Generated 2026-12-11T13:22:30; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (150 words, limit 300)

**Fig. 2 | CD19 has the lowest held-out correlation in every ensemble shown.** **a**, Pearson correlation across eight single markers. Blue bars show the mean over 2 held-out directions, and grey bars show estimated label-reliability upper bounds. The ceilings account only for additive null-label noise and exclude background-model error, with lower conservative estimates such as 0.421 for CD19 without detrending. Left rings show b10 (test draw 0). Right rings show b01 (test draw 1). The dashed line marks the 0.80 target. The two directions are fixed holdouts, with no standard deviations or hypothesis tests. **b**, Mean correlations by ensemble and marker in N136. Min and Mean summarize the eight marker values in each row. Plain-5 is the five-member plain-model ensemble. Control ens3 and N136 ens3 combine three control and three experimental seeds, respectively. N134 denotes the within-field-loss models and N136 denotes optical invariance and tail-stratified sampling. Individual seeds are omitted.

## Scientific claim

CD19 limits all eight ensemble comparisons, and the estimated v10 label ceilings for CD19 and CD56 lie below 0.80.

## How the data were obtained

N136 BSCCM_n136_per_marker.csv provides the measured E14-wcls0 b10 and b01 correlation for each marker. Their means equal N130 n130_per_marker.csv and the b10 values equal N125 e14_per_marker_r.csv to within 1e-9. N126 BSCCM_per_marker_ceiling_cc.csv gives rmax_mean_primary from variance of unstained-slide measurements through the v10 extraction. K041 documents background-model error separately, and K054 records the partial additive-noise bounds. N136 supplies all eight ensemble rows.

## Parameters

| parameter | value |
|---|---|
| label version | v10 |
| metric | Per-marker Pearson r over labelled test cells, arithmetically averaged across draw directions |
| target Pearson r | 0.8 |
| ceiling column | rmax_mean_primary |
| matrix range and rounding | 0.30–1.00, four decimal places |
| extended legacy reference | Common-11 Pearson r = 0.70703 for E14-wcls0 |

Recorded automatically: canvas paper 8.5 × 5.3543 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** Pearson correlation across eight single markers. Blue bars show the mean over 2 held-out directions, and grey bars show estimated label-reliability upper bounds. The ceilings account only for additive null-label noise and exclude background-model error, with lower conservative estimates such as 0.421 for CD19 without detrending. Left rings show b10 (test draw 0). Right rings show b01 (test draw 1). The dashed line marks the 0.80 target. The two directions are fixed holdouts, with no standard deviations or hypothesis tests.

**Why this plot.** Bars with one ring per direction show draw variation and its distance from the estimated ceiling.

**Axes.** x: –; y: Pearson r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · E14-wcls0 | 1 | 0.785 | n.a. | 0.785 | #3A6C9E |
| CD45 · Label ceiling | 1 | 0.999 | n.a. | 0.999 | #767E86 |
| CD123 · E14-wcls0 | 1 | 0.645 | n.a. | 0.645 | #3A6C9E |
| CD123 · Label ceiling | 1 | 0.98 | n.a. | 0.98 | #767E86 |
| CD19 · E14-wcls0 | 1 | 0.391 | n.a. | 0.391 | #3A6C9E |
| CD19 · Label ceiling | 1 | 0.749 | n.a. | 0.749 | #767E86 |
| CD56 · E14-wcls0 | 1 | 0.546 | n.a. | 0.546 | #3A6C9E |
| CD56 · Label ceiling | 1 | 0.763 | n.a. | 0.763 | #767E86 |
| CD14 · E14-wcls0 | 1 | 0.845 | n.a. | 0.845 | #3A6C9E |
| CD14 · Label ceiling | 1 | 0.966 | n.a. | 0.966 | #767E86 |
| CD16 · E14-wcls0 | 1 | 0.905 | n.a. | 0.905 | #3A6C9E |
| CD16 · Label ceiling | 1 | 1 | n.a. | 1 | #767E86 |
| HLA-DR · E14-wcls0 | 1 | 0.498 | n.a. | 0.498 | #3A6C9E |
| HLA-DR · Label ceiling | 1 | 0.962 | n.a. | 0.962 | #767E86 |
| CD3 · E14-wcls0 | 1 | 0.798 | n.a. | 0.798 | #3A6C9E |
| CD3 · Label ceiling | 1 | 0.984 | n.a. | 0.984 | #767E86 |

No significance test shown: The two draw directions are not replicates.

### Panel b – heatmap with the value in every cell

**Reading the panel.** Mean correlations by ensemble and marker in N136. Min and Mean summarize the eight marker values in each row. Plain-5 is the five-member plain-model ensemble. Control ens3 and N136 ens3 combine three control and three experimental seeds, respectively. N134 denotes the within-field-loss models and N136 denotes optical invariance and tail-stratified sampling. Individual seeds are omitted.

**Why this plot.** A labelled matrix shows marker-specific changes and aggregate scores in their original units.

## Arrangement of the panels

The first panel places the reference on the measurement scale. The matrix compares it with seven other ensembles.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values (declared repeat: The E14-wcls0 mean for each marker anchors the N136 matrix to the direction and ceiling comparison in panel a.).
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
