# Pooled CD16 correlation is 0.88 across cells and at most 0.34 within gate classes

Figure folder: paper version `BSCCM_celltype_within_paper.png` + `BSCCM_celltype_within_paper.svg` (US Letter, 8.5 × 5.6693 in, 3840 × 2561 px, panel letters drawn); slide version `BSCCM_celltype_within_slide.png` + `BSCCM_celltype_within_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_celltype_within.json`. Generated 2026-12-11T14:10:54; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (133 words, limit 300)

**Fig. S6 | Pooled CD16 correlation is 0.88 across cells and at most 0.34 within gate classes.** **a**, Correlations for the three pooled fluorescence readouts. Bars show all labelled cells for each readout (n = 1,191 cells across 252 fields) or one gated class. Lymphocytes, granulocytes and monocytes contribute 371, 544 and 176 cells across 180, 222 and 113 fields, respectively. Whiskers are field-bootstrap 95% intervals. Single-marker measurements have no overlap with class labels. Pooled CD123/HLA-DR/CD14 is omitted because its draw-1 all-antibody labels failed quality control and were masked. **b**, Share of measured and predicted variance explained by the three gates, using the same n = 1,091 gated cells for both quantities. Each bar is a single estimate without s.d. whiskers. CD45 and CD16 refer to the readouts on the pooled all-antibody slide.

## Scientific claim

Pooled CD16 correlation is 0.88 across cells and at most 0.34 within gate classes.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. The draw-0 all-antibody slide provides the three common-11 pooled readouts and the author gate labels. No held-out draw-0 cell pairs a single marker with an observed gate. Draw 1 has no recorded class gates. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| direction | b10 only, train draw 1 and test draw 0 split 2 |
| gate codes | {0: 'Lymphocyte', 1: 'Granulocyte', 2: 'Monocyte'} |
| bootstrap | 1,000 field draws with replacement per target and stratum, percentile 95% intervals, seed 139 |
| variance definition | Between-class sum of squares divided by total sum of squares on the same gated cells |
| label QC source | .agent-research/notebook/KNOWLEDGE.md:48 (K019, N023) |

Recorded automatically: canvas paper 8.5 × 5.6693 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – bar chart (mean, error bar, individual values)

**Reading the panel.** Correlations for the three pooled fluorescence readouts. Bars show all labelled cells for each readout (n = 1,191 cells across 252 fields) or one gated class. Lymphocytes, granulocytes and monocytes contribute 371, 544 and 176 cells across 180, 222 and 113 fields, respectively. Whiskers are field-bootstrap 95% intervals. Single-marker measurements have no overlap with class labels. Pooled CD123/HLA-DR/CD14 is omitted because its draw-1 all-antibody labels failed quality control and were masked.

**Why this plot.** Grouped estimates align the within-class results with the overall results. A single bar per readout would hide class differences.

**Axes.** x: –; y: Pearson r.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| Pooled CD3/CD19/CD56 · All | 1 | 0.818 | n.a. | 0.818 | #767E86 |
| Pooled CD3/CD19/CD56 · Lymphocyte | 1 | 0.294 | n.a. | 0.294 | #3A6C9E |
| Pooled CD3/CD19/CD56 · Granulocyte | 1 | 0.228 | n.a. | 0.228 | #55BDB2 |
| Pooled CD3/CD19/CD56 · Monocyte | 1 | 0.576 | n.a. | 0.576 | #A1CA8A |
| Pooled CD45 · All | 1 | 0.785 | n.a. | 0.785 | #767E86 |
| Pooled CD45 · Lymphocyte | 1 | 0.208 | n.a. | 0.208 | #3A6C9E |
| Pooled CD45 · Granulocyte | 1 | 0.0506 | n.a. | 0.0506 | #55BDB2 |
| Pooled CD45 · Monocyte | 1 | 0.174 | n.a. | 0.174 | #A1CA8A |
| Pooled CD16 · All | 1 | 0.876 | n.a. | 0.876 | #767E86 |
| Pooled CD16 · Lymphocyte | 1 | 0.0522 | n.a. | 0.0522 | #3A6C9E |
| Pooled CD16 · Granulocyte | 1 | 0.238 | n.a. | 0.238 | #55BDB2 |
| Pooled CD16 · Monocyte | 1 | 0.336 | n.a. | 0.336 | #A1CA8A |

No significance test shown: One correlation per gate and readout. Whiskers quantify field-sampling uncertainty.

### Panel b – bar chart (mean, error bar, individual values)

**Reading the panel.** Share of measured and predicted variance explained by the three gates, using the same n = 1,091 gated cells for both quantities. Each bar is a single estimate without s.d. whiskers. CD45 and CD16 refer to the readouts on the pooled all-antibody slide.

**Why this plot.** Paired bars show measured and modelled class separation. Class-specific variance shares would obscure their combined contribution.

**Axes.** x: –; y: Class variance share (η²).

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| Pooled CD3/CD19/CD56 · Measured | 1 | 0.719 | n.a. | 0.719 | #767E86 |
| Pooled CD3/CD19/CD56 · Predicted | 1 | 0.851 | n.a. | 0.851 | #3A6C9E |
| Pooled CD45 · Measured | 1 | 0.771 | n.a. | 0.771 | #767E86 |
| Pooled CD45 · Predicted | 1 | 0.805 | n.a. | 0.805 | #3A6C9E |
| Pooled CD16 · Measured | 1 | 0.912 | n.a. | 0.912 | #767E86 |
| Pooled CD16 · Predicted | 1 | 0.855 | n.a. | 0.855 | #3A6C9E |

No significance test shown: Each bar is one variance fraction over the same gated cells.

## Arrangement of the panels

Within-class correlations quantify agreement within each gate. Variance shares quantify how much signal the gates separate.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
