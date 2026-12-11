# CD56 seed means plateau after epoch 8, with family changes of -0.0073 to -0.0015

Figure folder: paper version `BSCCM_training_dynamics_markers_paper.png` + `BSCCM_training_dynamics_markers_paper.svg` (US Letter, 8.5 × 3.2283 in, 3840 × 1458 px, panel letters drawn); slide version `BSCCM_training_dynamics_markers_slide.png` + `BSCCM_training_dynamics_markers_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_training_dynamics_markers.json`. Generated 2026-12-11T14:10:53; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (182 words, limit 300)

**Fig. S5 | CD56 seed means plateau after epoch 8, with family changes of -0.0073 to -0.0015.** **a**, CD19 Pearson r, averaged over both directions per seed. From epoch 8 to 10, ConvNeXt-B changes by -0.0030 and Cytoland by +0.0150. Across panels, solid lines are seed means and dashed lines are the seed minima and maxima. ConvNeXt-L has eight seeds and the other families have two seeds each. ResNet-50 uses v9 log labels, and the other families use v10. The epoch-10 checkpoint supplies the final score. Intermediate held-out scores are diagnostic. **b**, HLA-DR Pearson r, averaged over both directions per seed. Changes from epoch 8 to 10 range from -0.0078 to +0.0103. **c**, CD56 Pearson r, averaged over both directions per seed. From epoch 8 to 10 the family mean changes range from -0.0073 to -0.0015. Seeds with a decline are 2/2 for ConvNeXt-B, 6/8 for ConvNeXt-L, 2/2 for ConvNeXt-S, 1/2 for Cytoland, 2/2 for ResNet-50. These mean changes are smaller in magnitude than the historical CD56 single-seed s.d. of 0.0101. GOAL.md records a single-seed s.d. of 0.0175 for the minimum-marker score.

## Scientific claim

CD56 seed means plateau after epoch 8, with family changes of -0.0073 to -0.0015.

## How the data were obtained

The per-epoch result.json log supplied observed r and counts. scripts/train_lf.py:1177–1182 saves predictions at the last epoch and scripts/train_lf.py:1219 serialises log[-1] as final. All selected runs used ten epochs and had final equal to the last log entry. The v10 final metrics matched the saved predictions. NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, Matplotlib 3.11.0.

## Parameters

| parameter | value |
|---|---|
| epochs | 1–10 |
| directions | Each model trained on the opposite draw. Both directions use split 2 of the test draw. |
| seed spread | Minimum and maximum, unsmoothed |
| labels | Native log truth, v9 for n048 ResNet-50 and v10 for other families |
| seed variability reference | .agent-research/notebook/GOAL.md:9–10, across ConvNeXt-L plain seeds |

Recorded automatically: canvas paper 8.5 × 3.2283 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – line / curve plot

**Reading the panel.** CD19 Pearson r, averaged over both directions per seed. From epoch 8 to 10, ConvNeXt-B changes by -0.0030 and Cytoland by +0.0150. Across panels, solid lines are seed means and dashed lines are the seed minima and maxima. ConvNeXt-L has eight seeds and the other families have two seeds each. ResNet-50 uses v9 log labels, and the other families use v10. The epoch-10 checkpoint supplies the final score. Intermediate held-out scores are diagnostic.

**Why this plot.** Epoch curves retain temporal order and dashed edges expose seed spread without occluding the means.

**Axes.** x: Fine-tuning epoch; y: CD19 Pearson r.

| series | points | colour |
|---|---|---|
| ResNet-50 | 10 | #767E86 |
| Cytoland | 10 | #55BDB2 |
| ConvNeXt-S | 10 | #A1CA8A |
| ConvNeXt-B | 10 | #CF832F |
| ConvNeXt-L | 10 | #B94A58 |

### Panel b – line / curve plot

**Reading the panel.** HLA-DR Pearson r, averaged over both directions per seed. Changes from epoch 8 to 10 range from -0.0078 to +0.0103.

**Why this plot.** Epoch curves retain temporal order and dashed edges expose seed spread without occluding the means.

**Axes.** x: Fine-tuning epoch; y: HLA-DR Pearson r.

| series | points | colour |
|---|---|---|
| ResNet-50 | 10 | #767E86 |
| Cytoland | 10 | #55BDB2 |
| ConvNeXt-S | 10 | #A1CA8A |
| ConvNeXt-B | 10 | #CF832F |
| ConvNeXt-L | 10 | #B94A58 |

### Panel c – line / curve plot

**Reading the panel.** CD56 Pearson r, averaged over both directions per seed. From epoch 8 to 10 the family mean changes range from -0.0073 to -0.0015. Seeds with a decline are 2/2 for ConvNeXt-B, 6/8 for ConvNeXt-L, 2/2 for ConvNeXt-S, 1/2 for Cytoland, 2/2 for ResNet-50. These mean changes are smaller in magnitude than the historical CD56 single-seed s.d. of 0.0101. GOAL.md records a single-seed s.d. of 0.0175 for the minimum-marker score.

**Why this plot.** Epoch curves retain temporal order and dashed edges expose seed spread without occluding the means.

**Axes.** x: Fine-tuning epoch; y: CD56 Pearson r.

| series | points | colour |
|---|---|---|
| ResNet-50 | 10 | #767E86 |
| Cytoland | 10 | #55BDB2 |
| ConvNeXt-S | 10 | #A1CA8A |
| ConvNeXt-B | 10 | #CF832F |
| ConvNeXt-L | 10 | #B94A58 |

## Arrangement of the panels

The three marker trajectories share a vertical scale so late changes can be compared directly.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
