# N138 rev4: fix the round-2 gate findings (gate ed0f017ea14682ae) + one user request

Same worktree, same rules as before (scratch /tmp/n138_codex, triad python, no commits, re-render in place, /home is at its file
quota: create no new files except where listed). Claude has edited make_setup.py, make_percell.py, make_per_marker.py and
make_celltype.py since your last run (round-1 fixes: per-axis per-cell limits, panel c of BSCCM_setup = labelled training cells,
caption fixes). Read the current files before editing. All findings below were reproduced by Claude.

1. AF1 major, BSCCM_progress panel a: the measured common-11 series stops at N130 and the .md says "The measured common-11 series
   ends at N130", but N128 (BSCCM_n128_s2_scores.csv, E14-wcls0 + pooled .708036), N132 (BSCCM_n132_scores.csv, E14-wcls0 + A + C
   .707931), N134 (BSCCM_n134_scores.csv, E14-wcls0 + n134_ens3 .707359) and N136 (BSCCM_n136_scores.csv, E14-wcls0 + n136_ens3
   .708065) measured higher values. Add the best GOAL column value per item from those tables to progress_legacy.csv (sourced) and
   to panel a under the existing rule (best measured within each label version). Caption: after the N125 re-base the legacy score
   is reported alongside, and these are combined-ensemble values. Remove the "ends at N130" sentence.
2. CF6 minor, BSCCM_progress panel b: progress_min8.csv mixes attempts with controls and reference arms. Add a role column
   (attempt | control/reference): control/reference = ctrl_*, control, single control, the plain Plain-5 and E14-wcls0 / E14 rows
   that serve as baselines inside an item; everything else = attempt. Draw control/reference points with a distinct grey marker and
   a legend entry. List in the .md the items in N125-N137 without a measured min8 (check each: e.g. N126, N129, N133, N137) and
   state that the single-seed arms above the E14 baseline (e.g. N128 single pooled .436) were not confirmed (KILL).
3. CF1 minor, BSCCM_setup panel c 'why' (make_setup.py): the sentence "per-marker test coverage follows the labelled training
   coverage of the other draw" is wrong. Test coverage follows each draw's own labelled coverage (split 2 is about 10 % of each
   draw: draw-0 CD19 test 1,299 vs draw-0 labelled 12,768); the training set of a direction is the other draw, so CD19 and CD3 are
   imbalanced in opposite ways across the two directions. Rewrite with numbers from setup.csv.
4. CF2 minor, BSCCM_setup panel a: the 'Prediction heads' box implies every member uses two-part / FOV offsets / panel heads.
   7 of 14 members are plain masked-MSE (setup_head_recipes.csv columns_used = 'all outputs'). Show both: plain MSE (7 members)
   and composite: two-part + FOV offsets (single markers) / panel head (pooled groups) (7 members); counts from the CSV, not typed.
5. User request, BSCCM_setup panel a: rename the encoder box "Fine-tuned CNN" to "Convolutional encoder" (sub-line e.g.
   "fine-tuned · source-draw SSL or Cytoland"); the user misread CNN as classifier network.
6. CF3 minor, BSCCM_setup caption: "Each slide, test slides included, is flat-field calibrated from its own unlabelled background
   pixels" overstates it. Per scripts/led_norm_stats.py and K048: global flat-field map (dataset authors' backgrounds_p50) + a
   per-slide scale from each slide's own background pixels (test slides included) + per-channel scale s_c from cells of both draws
   (leak shown negligible, <= 4.4 % per channel, N113). Reword accordingly (short).
7. CF4 minor, BSCCM_per_marker panel a caption: the grey ceiling bars (rmax_mean_primary) cover additive null-label noise only,
   not background-model error (K041, K054 [partial]); conservative variants are lower (e.g. CD19 rmax_mean_nodetrend .421 in
   BSCCM_per_marker_ceiling_cc.csv). Say so in one sentence.
8. CF5 minor, BSCCM_percell_b10/b01: arrangement says "high, intermediate and low agreement" but HLA-DR ranks 6th-7th of 8; use
   e.g. "highest (CD16), low (HLA-DR) and lowest (CD19)". Add: E12's b01 members were trained with the auxiliary class loss
   (w_cls 0.5), so per-marker r differs from the E14-wcls0 values of BSCCM_per_marker by up to about .03 (CD19 b01 .367 vs .401).
9. CF7 nit, BSCCM_celltype: add the majority-class accuracy (granulocytes 544/1,091 = 49.9 %) to the panel a caption and the n per
   gate to panel b (caption, or tick labels if it fits).
10. AF2 minor, figures/current/common.py table(): it always writes into the N138 data dir. Add an optional data_dir argument
   (default unchanged) so other scripts (N139 will import common.py) can write their own data dirs; keep output_dir as is.

Then re-run all six make_*.py scripts (exit 0), check: every caption <= 300 words; no "Notes:" auto-append and no
"mean ± s.d." sentence on count panels (grep the .md files); view each paper PNG. Update HANDBACK.md (rev4 section: finding ->
change -> file) and list commands + exit codes.
