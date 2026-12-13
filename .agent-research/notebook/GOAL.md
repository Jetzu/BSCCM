# Goal
goal: LF -> MARKER ALIGNMENT: a shared latent space computed from a label-free image from which EVERY surface marker is decoded with r >= .80 in a new blood draw (USER 2026-12-09)
metric: MIN over the 8 single markers (CD45, CD123, CD19, CD56, CD14, CD16, HLA-DR, CD3) of the per-marker Pearson r, each = mean over b10 and b01 (batch-held-out, inductive, targets_v5cx_v10.npz labels), decoded from ONE shared latent of the LF image (one encoder -> latent -> all marker readouts; ensembles of such models reported, flagged). Reported alongside: number of markers >= .80, mean over the 8, per-marker table, legacy common-11 GOAL (E14 .70325), and the same per-marker r on external jointly-measured datasets (Cleanet, S-BIAD452) when available
direction: higher
target: 0.80
target_source: USER 2026-12-09 (chat): "the goal is to have a correlation of r = 0.8 for all markers when decoded from the shared latent space for a label-free image" (after "we are raising the goal to 0.8")
best: 0.4128
best_item: N144
noise: 0.0175
noise_source: .agent-research/results/N125-review-common-11-goal-after-n110-record/e14_per_marker_r.csv (E14 per-marker table) + sd of the min-marker score over 6 ConvNeXt-L plain seeds (n110/n112 cnxl_plain s0,s1,s4-s7; per-marker sd CD19 .0175, CD123 .0226, CD56 .0101); single-model noise used conservatively for ensembles
constraints: SSL pretraining must EXCLUDE the held-out batch (inductive; N031: inductive ensemble .6527 vs transductive .6512 -- caveat resolved)
stall_limit: 5
stall_since: N125

rebase_history: N125 2026-12-09 common-11 mean -> min-over-8-single-markers r from a shared LF latent (user goal r>=.80 for all markers); E14 baseline: CD19 .376 (min), HLA-DR .491, CD56 .543, CD123 .635, CD45 .782, CD3 .798, CD14 .844, CD16 .904; 2/8 >= .80. Previous metric line: LF->MK common-11, RE-BASED 2026-11-17 (N051, user decision 'per-marker scale first'): batch-held-out Pearson r, mean over the 11 targets (all except grp:CD123/HLA-DR/CD14), averaged over b1to0 and b0to1, on targets_v5cx_v10.npz (per-marker asinh cofactor chosen by a pre-registered label-only rule; clean calibration; cross-fitted detrend). Legacy v5 score reported alongside (N031 .6527 on v5 = .6703 on v10; re-base, NOT progress) (best: 0.70325). Earlier: N023 v4->v5 (common-11); N051 v5->v10 (per-marker cofactor, 2026-11-17). Previous metric line: LF->MK common-11 (re-based N023): batch-held-out Pearson r, mean over 11 targets = all except grp:CD123/HLA-DR/CD14 (batch-1 pooled assay failed QC: below CD16 crosstalk; best = N014 model re-scored, not a new model), averaged over b1to0 and b0to1, targets_v5 labels; scripts/rescore_targets.py r_mean_common (= train_lf.py r_mean_markers_valid on v5). Legacy 12-target v4 metric stays reported alongside and is UNRESOLVED (best .5742, N014); grp:CD123/HLA-DR/CD14 reported separately
