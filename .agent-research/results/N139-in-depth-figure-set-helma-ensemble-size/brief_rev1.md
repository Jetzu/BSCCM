# N139 rev1 (Claude review of the 11 folders; same rules as brief.md)

1. BSCCM_uncertainty panel b (r per field, fields with >= 20 cells): fields hold 1-6 labelled cells (data/field_coverage.csv), so
   only 7 fields qualify and the panel is nearly empty. Drop it. State in the panel a caption how many fields each bootstrap
   resamples (82-396, data/uncertainty.csv n_fields) and the median cells per field.
2. BSCCM_uncertainty_slides: the slide x marker heatmap is diagonal (one stained slide per marker and draw), and the 'all' /
   'unstained' rows are empty. Replace it with grouped bars inside BSCCM_uncertainty as the new panel b: mean residual
   (predicted - measured, v10 units) per marker, test draw 0 vs test draw 1, whiskers = field-bootstrap 95 % CI (same 1,000
   resamples scheme), dashed zero line. Delete the BSCCM_uncertainty_slides folder.
3. BSCCM_training_dynamics: panel a (CD19) and panel b (min8) are near-duplicates because CD19 is almost always the minimum.
   Make panel a = mean8 and keep b = min8. BSCCM_training_dynamics_markers: three panels CD19, HLA-DR, CD56 (add CD19). Derive
   the lead sentences from the data (e.g. whether curves plateau after epoch ~7 and whether any family declines over epochs
   8-10; give the numbers), not "higher at epoch 10 than at epoch 1".
4. BSCCM_celltype_within: drop the pooled CD123/HLA-DR/CD14 readout. The b10 model learned it from draw-1 'all'-slide labels
   that fail QC (KNOWLEDGE K019; that group is also excluded from the common-11 metric), which explains its negative r. Say in
   one caption sentence why it is omitted. Keep CD3/CD19/CD56, CD45 and CD16 pooled readouts.
5. Re-run both scripts (exit 0), re-check captions <= 300 words, no pfig "Notes:" auto-appends, view every changed PNG
   (paper + slide), and update HANDBACK.md with a rev1 section (finding -> change -> file, commands + exit codes).
