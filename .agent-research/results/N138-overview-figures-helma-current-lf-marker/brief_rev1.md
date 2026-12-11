# N138 revision 1 (same worktree, same rules as brief.md)

Good work. Four changes, then re-render ALL figures and update the data CSVs, .md captions and your HANDBACK.md:

1. `BSCCM_progress` panel b: remove the "best through item" step line. No attempt since the re-base passed its pre-registered bar
   (INDEX outcomes N126-N136: KILL/FLAT/WORSE), and GOAL.md's official best is still E14 at .376; a running maximum over 1-seed arms
   (the .436 jump at N128) reads as a record that does not exist. Instead draw the E14 baseline .376 as a solid reference line (plus
   the .80 target dashed), keep every measured point (ensemble vs single model by colour), and state in the caption that single-seed
   values carry seed noise .0175 (GOAL.md) and that none exceeded its pre-registered bar. Panel a is fine; make its caption say the
   step line is the best measured value, not the official record history (records: N085 .6967 is the last confirmed one in HANDOFF B2;
   E14 .70325 and E14-wcls0 .70707 are reported in K052/K056 - quote exactly what the notebook calls them).
2. Per-cell figures: replace the six `BSCCM_percell*` folders with TWO: `BSCCM_percell_b10` (test draw 0) and `BSCCM_percell_b01`
   (test draw 1), each with the same three representative markers: CD16 (highest r), HLA-DR (middle), CD19 (lowest; it sets the
   GOAL). Use one shared colour scale per figure (one colourbar, labelled). Keep `percell_summary.csv` with all 8 markers x 2
   directions (r, n) so nothing is lost. Delete the old folders.
3. `BSCCM_setup` panel b: the ensemble mixes ResNet-50, Cytoland ConvNeXtV2-T, ConvNeXt-S/B/L members, so draw ONE generic member:
   input box ([B, 24, 128, 128], 23 LED patterns + phase), encoder box "CNN encoder, SSL-initialised" with the member families listed
   in the sub-lines (or leave the families to the ensemble box only), pooled embedding, heads, ensemble mean. Drop "48 channels with
   presence" unless it holds for every member (if some members take extra presence-mask channels, say so in the caption, not in the
   box). Every remaining number must still be verified from result.json args.
4. `BSCCM_per_marker` panel a: b10 and b01 must be distinguishable without relying on ring size: same ring size, b10 ring offset left
   and b01 ring offset right within the bar (legend: "b10 (left)", "b01 (right)" or equivalent), or another pfig-compliant encoding.

Run all four make scripts to completion, look at every paper and slide PNG, and report commands + exit codes in the handback.
