# Label-free marker prediction is evaluated across two held-out blood draws

Figure folder: paper version `BSCCM_setup_paper.png` + `BSCCM_setup_paper.svg` (US Letter, 8.5 × 4.685 in, 3840 × 2116 px, panel letters drawn); slide version `BSCCM_setup_slide.png` + `BSCCM_setup_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_setup.json`. Generated 2026-12-11T13:22:30; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (288 words, limit 300)

**Fig. 1 | Label-free marker prediction is evaluated across two held-out blood draws.** **a**, Inductive in-domain SSL uses source-draw images only; Cytoland ConvNeXtV2-T uses external pretraining. 7 plain members use masked mean squared error (MSE) for all targets. 7 composite members use two-part regression and training-only field-of-view (FOV) offsets for single markers, plus a panel head for pooled groups. Auxiliary class heads contribute zero loss because b10 has no source gate labels and b01 uses zero class weight. Normalisation uses the authors’ global backgrounds_p50 map, a scale from each slide’s background pixels (including test slides), and per-channel scales from both draws. The N113 single-draw estimates differed by at most 4.4% per channel. Two ResNet-50 members were fine-tuned on cofactor-150 targets and the other 12 on v10. E14-wcls0 averages 14 member predictions equally per direction. B denotes the batch dimension and D the encoder-dependent embedding width. **b**, Labelled split-2 cells tested in b10 (train draw 1, test draw 0) and b01 (train draw 0, test draw 1). Marker fine-tuning uses source-draw labels. For each of eight single markers, Pearson r is averaged over both directions, and GOAL is the minimum of those means (target 0.80). The split contains 11,286 cells with any single marker in draw 0 and 19,504 in draw 1. Bar height gives n = the number of cells with finite, observed v10 labels per marker and draw; bars are counts, without standard deviations or hypothesis tests. **c**, Labelled training cells per single marker in the source draw (draw 1 trains b10, draw 0 trains b01; 269,283 and 127,946 training cells in total). Bar height gives n = labelled cells per marker and draw; bars are counts, without standard deviations or hypothesis tests. Colours match panel b.

## Scientific claim

Each evaluation exchanges source and test draws. Single-marker coverage varies between draws, with CD19 measured in 722 cells in test draw 1.

## How the data were obtained

Draw counts come from bsccm_index.parquet (global_index and batch), cross-checked against targets_v5cx_v10.npz (batch, split, mask, Y, cls3, cls10 and hist_row) and cellmeta.npz (slide). The evaluated split-2 rows are verified against the G column of Helma n110_cnxl_plain_s0_b10/b01 eval_preds.npz. The member roster is established by the N085 and N110 scorers and N130 n130_members_b01.csv. Helma provides the E12 component result.json arguments. The eight ConvNeXt-B400 component recipe entries use their N103 twins following the N110 recipe-matching check. The B400 SSL schedule continues the 200-epoch N103 checkpoint for another 200 epochs, as configured in n110_ssl_B400.sbatch. The cf150 and v10 builds both derive gate labels independently of the fluorescence cofactor in scripts/make_targets_v3.py. The N130 archived b01 commands specify a zero class-loss weight. The Cytoland architecture and pretraining provenance follow bsccm/cytoland.py. In-domain SSL excludes the test draw. LED normalisation follows scripts/led_norm_stats.py and K048. N113 xf1_sc_by_draw.csv reports the per-channel comparison with single-draw scaling. Training rows follow scripts/train_lf.py: every source-draw cell with any marker mask or coarse gate label, all splits, Giemsa-paired cells excluded; their number equals n_train in the n110_cnxl_plain_s0 result.json of each direction. The masked loss uses a marker only where it is measured. Panels b and c report counts without standard deviations or hypothesis tests.

## Parameters

| parameter | value |
|---|---|
| current goal | GOAL.md, min across 8 single-marker Pearson correlations, target 0.80 |
| labels | Scored on v10. Thirteen regression targets comprise eight single markers, four pooled spectral groups and autofluorescence. The two n048 ResNet-50 members (v9_base, v9_zoom2) were fine-tuned on cofactor-150 targets (targets_v5cx_cf150.npz) in both directions; the other 12 members on v10. |
| input zoom | Three ResNet-50 component runs (n048_v9_zoom2, n065_tpfov_z2, n065_panel_z2) crop the central 64 x 64 pixels and upsample them bilinearly to 128 x 128 (--zoom 2); all other runs use the full crop. |
| auxiliary class loss | Inactive in both directions. In b10 both gate arrays are −1 on every source-draw cell. In b01 all 27 N130 commands specify --w-cls 0. |
| tensor shapes | [B, D] denotes the pooled feature with encoder-dependent width. [B, 13] denotes the marker-regression outputs before the single-marker selection. |
| evaluated cells by test draw | Draw 0: 13,113. Draw 1: 26,322. |
| family construction | Plain members can average seeds. Composite members take the single-marker and pooled-group columns from separate runs following the scorer. |

Recorded automatically: canvas paper 8.5 × 4.685 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – plot

**Reading the panel.** Inductive in-domain SSL uses source-draw images only; Cytoland ConvNeXtV2-T uses external pretraining. 7 plain members use masked mean squared error (MSE) for all targets. 7 composite members use two-part regression and training-only field-of-view (FOV) offsets for single markers, plus a panel head for pooled groups. Auxiliary class heads contribute zero loss because b10 has no source gate labels and b01 uses zero class weight. Normalisation uses the authors’ global backgrounds_p50 map, a scale from each slide’s background pixels (including test slides), and per-channel scales from both draws. The N113 single-draw estimates differed by at most 4.4% per channel. Two ResNet-50 members were fine-tuned on cofactor-150 targets and the other 12 on v10. E14-wcls0 averages 14 member predictions equally per direction. B denotes the batch dimension and D the encoder-dependent embedding width.

**Why this plot.** One row follows the prediction flow and places training variants beside the corresponding component.

### Panel b – bar chart (mean, error bar, individual values)

**Reading the panel.** Labelled split-2 cells tested in b10 (train draw 1, test draw 0) and b01 (train draw 0, test draw 1). Marker fine-tuning uses source-draw labels. For each of eight single markers, Pearson r is averaged over both directions, and GOAL is the minimum of those means (target 0.80). The split contains 11,286 cells with any single marker in draw 0 and 19,504 in draw 1. Bar height gives n = the number of cells with finite, observed v10 labels per marker and draw; bars are counts, without standard deviations or hypothesis tests.

**Why this plot.** Grouped counts expose small evaluation groups that would be obscured by a draw-wide sample size.

**Axes.** x: –; y: Labelled test cells.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Draw 0 | 1 | 987 | n.a. | 987 | #3A6C9E |
| CD45 · Draw 1 | 1 | 2.23e+03 | n.a. | 2.23e+03 | #55BDB2 |
| CD123 · Draw 0 | 1 | 1.82e+03 | n.a. | 1.82e+03 | #3A6C9E |
| CD123 · Draw 1 | 1 | 2.97e+03 | n.a. | 2.97e+03 | #55BDB2 |
| CD19 · Draw 0 | 1 | 1.3e+03 | n.a. | 1.3e+03 | #3A6C9E |
| CD19 · Draw 1 | 1 | 722 | n.a. | 722 | #55BDB2 |
| CD56 · Draw 0 | 1 | 1.5e+03 | n.a. | 1.5e+03 | #3A6C9E |
| CD56 · Draw 1 | 1 | 2.11e+03 | n.a. | 2.11e+03 | #55BDB2 |
| CD14 · Draw 0 | 1 | 1.77e+03 | n.a. | 1.77e+03 | #3A6C9E |
| CD14 · Draw 1 | 1 | 2.17e+03 | n.a. | 2.17e+03 | #55BDB2 |
| CD16 · Draw 0 | 1 | 1.01e+03 | n.a. | 1.01e+03 | #3A6C9E |
| CD16 · Draw 1 | 1 | 2.91e+03 | n.a. | 2.91e+03 | #55BDB2 |
| HLA-DR · Draw 0 | 1 | 2.27e+03 | n.a. | 2.27e+03 | #3A6C9E |
| HLA-DR · Draw 1 | 1 | 3.42e+03 | n.a. | 3.42e+03 | #55BDB2 |
| CD3 · Draw 0 | 1 | 629 | n.a. | 629 | #3A6C9E |
| CD3 · Draw 1 | 1 | 2.97e+03 | n.a. | 2.97e+03 | #55BDB2 |

No significance test shown: counts, not replicates

### Panel c – bar chart (mean, error bar, individual values)

**Reading the panel.** Labelled training cells per single marker in the source draw (draw 1 trains b10, draw 0 trains b01; 269,283 and 127,946 training cells in total). Bar height gives n = labelled cells per marker and draw; bars are counts, without standard deviations or hypothesis tests. Colours match panel b.

**Why this plot.** Test coverage tracks each draw’s own label coverage. Draw-0 CD19 has 1,299 split-2 cells out of 12,768 labelled draw-0 cells (10.2%). Each direction trains on the opposite draw. CD19 has more training labels in draw 0 than in draw 1 (12,768 versus 7,736), while CD3 has fewer (6,538 versus 31,332).

**Axes.** x: –; y: Labelled training cells.

| group | n | mean | s.d. | median | colour |
|---|---|---|---|---|---|
| CD45 · Draw 0 | 1 | 1.1e+04 | n.a. | 1.1e+04 | #3A6C9E |
| CD45 · Draw 1 | 1 | 2.2e+04 | n.a. | 2.2e+04 | #55BDB2 |
| CD123 · Draw 0 | 1 | 1.82e+04 | n.a. | 1.82e+04 | #3A6C9E |
| CD123 · Draw 1 | 1 | 3.09e+04 | n.a. | 3.09e+04 | #55BDB2 |
| CD19 · Draw 0 | 1 | 1.28e+04 | n.a. | 1.28e+04 | #3A6C9E |
| CD19 · Draw 1 | 1 | 7.74e+03 | n.a. | 7.74e+03 | #55BDB2 |
| CD56 · Draw 0 | 1 | 1.42e+04 | n.a. | 1.42e+04 | #3A6C9E |
| CD56 · Draw 1 | 1 | 2.31e+04 | n.a. | 2.31e+04 | #55BDB2 |
| CD14 · Draw 0 | 1 | 1.84e+04 | n.a. | 1.84e+04 | #3A6C9E |
| CD14 · Draw 1 | 1 | 2.52e+04 | n.a. | 2.52e+04 | #55BDB2 |
| CD16 · Draw 0 | 1 | 9.4e+03 | n.a. | 9.4e+03 | #3A6C9E |
| CD16 · Draw 1 | 1 | 2.79e+04 | n.a. | 2.79e+04 | #55BDB2 |
| HLA-DR · Draw 0 | 1 | 2.09e+04 | n.a. | 2.09e+04 | #3A6C9E |
| HLA-DR · Draw 1 | 1 | 3.3e+04 | n.a. | 3.3e+04 | #55BDB2 |
| CD3 · Draw 0 | 1 | 6.54e+03 | n.a. | 6.54e+03 | #3A6C9E |
| CD3 · Draw 1 | 1 | 3.13e+04 | n.a. | 3.13e+04 | #55BDB2 |

No significance test shown: counts, not replicates

## Arrangement of the panels

The prediction flow and its training variants precede the labelled coverage of the held-out tests (b) and of the source-draw training sets (c).

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
