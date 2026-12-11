# Pairwise E12 residual correlations span 0.88–0.97

Figure folder: paper version `BSCCM_ensemble_size_residuals_paper.png` + `BSCCM_ensemble_size_residuals_paper.svg` (US Letter, 8.5 × 6.0236 in, 3840 × 2721 px, panel letters drawn); slide version `BSCCM_ensemble_size_residuals_slide.png` + `BSCCM_ensemble_size_residuals_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_ensemble_size_residuals.json`. Generated 2026-12-11T14:10:50; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (42 words, limit 300)

**Fig. S2 | Pairwise E12 residual correlations span 0.88–0.97.** **a**, Cells show Pearson correlations of prediction errors for pairs of E12 members, averaged over eight markers and two directions. Rows and columns group members by encoder family. The unit diagonal shows autocorrelation.

## Scientific claim

Pairwise E12 residual correlations span 0.88–0.97.

## How the data were obtained

N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values. Each member residual equals prediction minus measurement. For each marker and direction, the correlation used the common labelled cells of both members. The 16 correlations were averaged equally. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| members | {'n048_v9_base': 'R50-base', 'n048_v9_zoom2': 'R50-zoom', 'comp_base': 'R50-comp', 'comp_z2': 'R50-zc', 'n053_cytoland': 'Cyto-plain', 'comp_cyto': 'Cyto-comp', 'cnxs_plain': 'S-plain', 'cnxs_comp': 'S-comp', 'n103_cnxb_plain': 'B-plain', 'n103_cnxb_comp': 'B-comp', 'n110_cnxl_plain': 'L-plain', 'n110_cnxl_comp': 'L-comp'} |
| unit | 12 archived E12 members, including composites |
| range | 0.85–1.00 for display |
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |

Recorded automatically: canvas paper 8.5 × 6.0236 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – heatmap with the value in every cell

**Reading the panel.** Cells show Pearson correlations of prediction errors for pairs of E12 members, averaged over eight markers and two directions. Rows and columns group members by encoder family. The unit diagonal shows autocorrelation.

**Why this plot.** A labelled heatmap exposes family blocks and individual pairs. The mean alone would obscure pairwise structure.

## Arrangement of the panels

Single-panel figure.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
