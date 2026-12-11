# N139 rev2 - gate round-1 fixes (Claude reproduced CF1/CF2 first-hand)

Same rules as brief.md / brief_rev1.md (pfig.deliver, Nature register, edit only this output dir, scratch in /tmp/n139_codex,
re-run collect.py + make_figures.py, both must exit 0; never write outside this dir; keep the provenance source columns).

1. CF1 (major, reproduced). BSCCM_calibration_deciles: the top CD19 decile residual is not distinguishable from zero.
   Claude's check (field bootstrap, 2000 resamples of (slide, fov) fields within the bin): b10 decile 10 mean(pred-meas) +0.139,
   95% CI [-0.049, 0.292] (97 fields); b01 decile 10 -0.068, CI [-0.214, 0.062] (45 fields).
   Fix: in collect.py add field-bootstrap 95% percentile intervals of the mean MEASURED value for every bin
   (all three markers, both directions; same resampling scheme as bootstrap(): multinomial over fields within the bin,
   1,000 resamples, fixed SEED) as columns measured_lo / measured_hi in calibration_deciles.csv; draw them as vertical black whiskers
   on every bin point. Rewrite the title / claim descriptively, e.g. "E12 decile means follow the identity line with compression;
   the top-decile CD19 deviations (+0.14 and -0.07) lie within field-bootstrap 95% intervals". No over/under-prediction claim.
   Caption: state the CI definition, that cells within a field are resampled together, and the field counts.
2. CF2 (major, reproduced). BSCCM_training_dynamics_markers title over-interprets. Per-seed direction-averaged CD56 change 8->10:
   ConvNeXt-B -0.0073 (sd .0090, n=2, 2/2 decline), ConvNeXt-L -0.0064 (sd .0073, n=8, 6/8), ConvNeXt-S -0.0043 (sd .0017, 2/2),
   Cytoland -0.0015 (sd .0068, 1/2), ResNet-50 -0.0055 (sd .0002, 2/2). Rewrite the lead: CD56 r plateaus from epoch 8; mean
   change -0.0073 to -0.0015 per family, within seed spread; report the decline counts and that GOAL.md puts single-seed sd at 0.0175.
   Drop "falls ... across all five families". Check BSCCM_training_dynamics wording for the same issue.
3. CF3. BSCCM_uncertainty caption: add one sentence that the intervals resample fields within the single labelled slide per marker
   and draw, so they do not include slide-to-slide or batch variation.
4. CF5. BSCCM_ensemble_size: lead should not cherry-pick k=6; use the full curve (median min8 0.314 at k=1, 0.366 at k=5,
   0.372 at k=12, near-flat from k=5). Caption: the pool is the archived E12 composition (members chosen in N085/N110),
   and the interquartile range narrows near k=12 partly because only 66, 12 and 1 distinct subsets exist at k=10, 11, 12.
5. AF1. Renumber after the S8 removal: BSCCM_calibration S8, BSCCM_calibration_deciles S9, BSCCM_labels S10
   (make_figures.py fig_no + HANDBACK.md).
6. AF2. grouped() bypasses pfig bar bookkeeping: the .md labels grouped bars "scatter plot" / "plot" and no no_stats reason is
   recorded. Use common.grouped_bars (~/BSCCM/figures/current/common.py) or pfig.bar so pfig records the panel type; on every
   bar panel without stars call pfig.no_stats(ax, reason) with a true reason (e.g. one estimate per ensemble; family tests live in S3;
   bootstrap intervals, not seeds). Do not edit ~/BSCCM/figures/current/ (landed N138 code); wrap locally if needed.
7. AF3. BSCCM_encoders panel b: ViT families reuse CNN colours (DINOv3-B = Cytoland seafoam, DINOv3-S = ConvNeXt-S sage).
   Give ViTs a colouring that does not collide with the CNN families within the figure (e.g. ViTs in one neutral grey, names on the
   axis), or split; respect <=6 coloured groups. Remove the dead slide_residual.csv write from collect.py and delete
   data/slide_residual.csv.
NOT to change: stars at n = 2 (CF4 rejected: house rule requires stars whenever a group has >=2 values; the n is in the caption).

Re-verify: all CSV provenance, captions <= 300 words, no pfig "Notes:" auto-append, every PNG 3840 wide (slides 3840x2160), and view
every changed PNG. Append a "## Rev2" section to HANDBACK.md (one bullet per item, numbers + links), exit codes and timings.
