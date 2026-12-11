# E14 remains the registered eight-marker baseline after the metric re-base

Figure folder: paper version `BSCCM_progress_paper.png` + `BSCCM_progress_paper.svg` (US Letter, 8.5 × 5.3543 in, 3840 × 2418 px, panel letters drawn); slide version `BSCCM_progress_slide.png` + `BSCCM_progress_slide.svg` (16:9 slide, 13.3333 × 7.5 in, 3840 × 2160 px, no panel letters; the panels keep the letters a, b, ... of this description); statistics `BSCCM_progress.json`. Generated 2026-12-11T13:24:28; caption style: nature (biology / chemistry), see CAPTION_STYLE.md. Panel letters a, b, ... follow the reading order; they are drawn on the paper version only.

## Caption (195 words, limit 300)

**Fig. 4 | E14 remains the registered eight-marker baseline after the metric re-base.** **a**, Common-11 Pearson correlation by notebook item. Rings mark increases in the best measured value within each label version, held by the step line. Handoff section B2 lists N085 at 0.6967 as its last confirmed record. K052 calls E14 at 0.70325 a “new record vs E8 .6967”. K056 reports “E14-wcls0 .70703 (legacy metric)”. The colour change marks the v5 to v10 label transition. After the N125 metric re-base, common-11 was reported alongside min8. The N128, N132, N134 and N136 additions are combined-ensemble scores. The dashed line marks the historical 0.70 target. **b**, Minimum correlation across eight single markers by item. Coloured rings distinguish single-model and ensemble attempts. Grey squares mark controls and reference arms. The solid line marks the official E14 baseline at 0.376, and the dashed line marks the 0.80 target. Single-seed values carry an estimated seed standard deviation of 0.0175 (GOAL.md). Single-seed scores above the baseline did not establish confirmed gains, including the N128 pooled model (min8 = 0.436, KILL verdict). N126, N129, N133 and N137 have no new measured min8. Each completed attempt fell short of its pre-registered bar.

## Scientific claim

The official eight-marker best remains E14 at 0.376. None of the completed attempts since the metric re-base exceeded its pre-registered bar.

## How the data were obtained

Legacy measurements use figures/overview/data/progress.csv, with the same-model v5 and v10 re-scores from HANDOFF_2026-12-08.md B2 and the E10, E12, E14 and E14-wcls0 rows of the N110 and N130 score tables. The v3 and v4 values in B2 used twelve targets and are excluded from common-11. The N128, N132, N134 and N136 score tables contribute each item's highest GOAL value. Only increases appear on the step line. The N111 result was not confirmed in N112, and both are below the N110 E14 score. The min8 panel uses the N125 E14 baseline and newly scored BSCCM held-out arms and new controls in the N127–N136 result tables, including individual seeds where reported. GOAL.md gives the official best and seed noise, and the INDEX.md outcomes give the pre-registered verdicts. Identical reused controls are omitted at later items. The N128 Stage 1 results are from a different evaluation and are excluded. Skipped items: N126 (estimated label ceilings), N129 (no score table), N133 (review of existing scores), N137 (no score table).

## Parameters

| parameter | value |
|---|---|
| legacy target | 0.7 |
| current target | 0.8 |
| current minimum | Minimum across eight single-marker correlations after averaging the two draw directions |
| legacy metric | Mean across the eleven common targets, averaged across draw directions |
| position along x | Notebook item index. Within-item offsets separate points. |
| legacy step | Best measured value within each label era, without smoothing. |
| official min8 best | E14, 0.376 |
| single-seed noise | Standard deviation 0.0175 over the ConvNeXt-L plain seeds in GOAL.md. |

Recorded automatically: canvas paper 8.5 × 5.3543 in / slide 13.3333 × 7.5 in; Arial; palette d (colour-blind safe).

## Panels

### Panel a – scatter plot

**Reading the panel.** Common-11 Pearson correlation by notebook item. Rings mark increases in the best measured value within each label version, held by the step line. Handoff section B2 lists N085 at 0.6967 as its last confirmed record. K052 calls E14 at 0.70325 a “new record vs E8 .6967”. K056 reports “E14-wcls0 .70703 (legacy metric)”. The colour change marks the v5 to v10 label transition. After the N125 metric re-base, common-11 was reported alongside min8. The N128, N132, N134 and N136 additions are combined-ensemble scores. The dashed line marks the historical 0.70 target.

**Why this plot.** A step line preserves the discrete timing of new maxima and the interruption at the label re-base.

**Axes.** x: –; y: Common-11 Pearson r.

### Panel b – scatter plot

**Reading the panel.** Minimum correlation across eight single markers by item. Coloured rings distinguish single-model and ensemble attempts. Grey squares mark controls and reference arms. The solid line marks the official E14 baseline at 0.376, and the dashed line marks the 0.80 target. Single-seed values carry an estimated seed standard deviation of 0.0175 (GOAL.md). Single-seed scores above the baseline did not establish confirmed gains, including the N128 pooled model (min8 = 0.436, KILL verdict). N126, N129, N133 and N137 have no new measured min8. Each completed attempt fell short of its pre-registered bar.

**Why this plot.** Individual arm scores show the spread across attempts relative to the fixed baseline.

**Axes.** x: Notebook item; y: Minimum of eight marker r.

## Arrangement of the panels

The legacy measurements describe the earlier benchmark. The current scores use the eight-marker objective on v10 labels.

## Automatic checks passed at save

- Layout: no overlapping text, marks never touch data; fonts >= 5 pt; Arial, black text; solid fills.
- Redundancy: no two panels plot the same values.
- Statistics (n, test, correction, exact adjusted p, error-bar definition, correlation coefficients) are in the caption above and in the .json; the figure prints them only where a panel asks for it (correlation, fit).
- Caption register: no contractions, colloquial or evaluative words; complete sentences.
