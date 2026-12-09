# First-hand check of the assumption-breaker's top claim (Claude, 2026-12-09; targets_v5cx_v10.npz, CPU)
Command: python3 -I on /p/scratch/hai_1421/bsccm/targets_v5cx_v10.npz, per target x slide: n, mean, sd, censored fraction.
- CONFIRMED: every single-marker target has exactly ONE slide per draw (CD45 s0/s5, CD123 s1/s7, CD19 s3/s6, CD56 s4/s12, CD14 s9/s21,
  CD16 s10/s20, HLA-DR s11/s16, CD3 s15/s18) -> draw = slide = staining session for 8 of 11 GOAL targets.
- CONFIRMED: draw-1 'all' replicates differ: grp:CD3/CD19/CD56 mean +.14 (s13 rep1) vs -.16 (s14 rep0); grp:CD16 -.16 vs +.17;
  grp:CD45 sd .73 vs 1.22, censored .32 vs .04. Single-marker labels are per-slide standardised (mean ~0, sd ~1), except CD19 sd .52/.36
  and CD3 censored .43 (draw 1) vs .09.
- QUANTIFIED: a perfect per-cell predictor that misses only the per-slide offset loses little on the pooled draw-1 targets:
  r(Y, Y - slide mean) = .9887 (grp:CD3/CD19/CD56), .9993 (grp:CD45), .9863 (grp:CD16) -> slide OFFSETS cost <= .014 r on 3 of 11 targets,
  i.e. <= ~.004 GOAL. They do not explain a .10 gap. Slide SCALE / censoring / staining differences (CD3 censoring .43 vs .09, CD19 sd)
  are not captured by this check.
Implication for the .80 target: label offsets are not the ceiling; the remaining gap is LF-visible information (within-type marker variation)
plus the draw/slide shift; no measurement of the LF-information ceiling exists (best in-distribution reference N106 b01 .7188).

# First-hand check of red-team findings 2 and 11 (Claude, 2026-12-09)
- Finding 2 REPRODUCED (results/N066-*/n066_perslide.csv): b01 grp:CD45 r .881 on all/batch_1/rep1 (n 1242) vs .578 on rep0 (n 1565),
  pooled .660 -> slide-level variation within draw 1 exceeds the cross-draw gap.
- Finding 11 REPRODUCED (results/N106-*/n106_scores.csv, max over the 4 arms per target x direction incl. the same-slide both-draw
  reference): best-of-arms GOAL .7208. Per target (b01/b10): CD19 .359/.364, HLA-DR .581/.576, CD56 .620/.500, CD123 .630/.628,
  grp:CD45 .709/.855; CD16 .902/.909, CD14 .843/.853. Caveat: the reference arm is a 2-seed ResNet-50, not E14-strength, so the bound is
  loose by roughly the E14-vs-single gap (~.02-.03), not by .08.
=> .80 needs ~+.08 on every target; four targets (CD19, HLA-DR, CD56, CD123) sit at .36-.63 even with test-slide labels. Whether
   .80 is reachable depends on their label reliability, which has never been measured (K050 split-half not valid).
