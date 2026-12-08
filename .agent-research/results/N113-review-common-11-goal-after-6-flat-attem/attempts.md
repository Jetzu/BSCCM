# N113 attempts since the last review (N102, 2026-11-29). GOAL best .6967 (N085 E8), noise .0027, bar .7021, target .70.
| item | scale | change | value | vs best (noise units) |
|---|---|---|---|---|
| N103 | module | ConvNeXt-B 200-ep in-domain SSL (source draw only) + plain/composite fine-tunes as 2 new members (E10) | .6993 | +.0026 (1.0 x) |
| N104 | paradigm | input-view members (only BF/DPC/phase or only darkfield channels, absent-channel masking) added to E8 | .6967 | 0 |
| N105 | knob | drop rep0 'all'-slide pooled labels of draw 1 from b10 training (training-side label QC) | .6712 single | worse |
| N108 | knob | replicate the N099 pseudo-label student; ConvNeXt-S student (best single for release) | void (not a GOAL attempt) | - |
| N110 | module (open) | ConvNeXt-L 200-ep SSL members (E12) + ConvNeXt-B SSL continued to 400 ep (E14 pending) | E12 .7008 interim | +.0041 (1.5 x) |
| N111 | knob | ConvNeXt-L plain seeds as separate members (= L family up-weighted to 4/15); test-informed design | .70227 raw; .7017 on all 8 seeds | not confirmed |
| N112 | knob | N111 with untouched seeds s4-s7 | .7013 | +.0046 (1.7 x) |
Analyses in the same window: N106 both-draw reference (b01 .7188 vs inductive .6869; confounded by volume + image exposure),
N107 test-slide calibration sensitivity (-.0068 single model), N109 equal-budget mixture (+.015 single, CD123 collapses).
N113 diagnosis (n113_diag.py): all 19 current members vs E8 record: +.0050 (point; bootstrap mean .0053), paired field-bootstrap 95 % [+.0011, +.0096], P(<=0) .007.

All 6 attempts assumed that the remaining error is ensemble variance / encoder capacity of the SAME supervised regression on the
SAME draw-0-or-draw-1 source labels and the SAME inputs, i.e. that the deficit can be bought by more / larger / reweighted members,
rather than being a bias shared by every member (CD19, HLA-DR, CD56, CD123, b01 grp:CD45) that comes from the draw shift and the label errors.
