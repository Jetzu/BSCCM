# N125 look-back: attempts since the last progress (stall counted from N023; last improved N110 E14 .70325; noise .0027, bar now .7087)
Source: `~/.claude/skills/work-log/bin/stall.sh --table` + items.
- N111 (unlabelled/n.a. in table) - see INDEX.
- N114 module flat .69303 - source-OOF cross-head stacked ridge readout on all head outputs (held-out source split-2), applied to E12/all-19.
- N115 module flat .70092 - DSU feature-statistic uncertainty (single-source DG) in ConvNeXt-L plain; = an ordinary 13th seed.
- N116 module worse .68716 - lineage-specialist cascade (ConvNeXt-L trained on one predicted lineage), 50/50 blend with E12.
- N117 knob flat .70153 - drop draw-0 gate CE loss from b01 L plain; single +.019 (screen PASS) but 1 of 12 members -> ensemble +.0007.
- N119 module flat .70128 - Rank-N-Contrast per-target feature ordering loss; = ordinary seed; within-lymph HLA-DR/CD19 not fixed.
- N120 module worse .68888 - lineage-conditional source-OOF stacked readout; HLA-DR b01 within-lymph .16->.38 but b10 .24->.15.
- (N118/N121 analysis: label-side registration / tight-aperture labels FAIL QC; N110 IMPROVED .70325 via longer in-domain SSL B400 + ConvNeXt-L.)

All 6 attempts assumed that the remaining cross-draw error can be removed by changing how a model READS the BSCCM source draw
(readout, loss, robustness perturbation, specialisation) while the training signal stays the single BSCCM source draw's labels; the only
thing that moved the goal (N085, N103, N110) changed the REPRESENTATION via more/longer in-domain SSL, not the readout.
