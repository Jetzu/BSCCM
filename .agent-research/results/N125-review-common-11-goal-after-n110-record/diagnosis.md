# N125 diagnosis (Claude, 2026-12-09)
State: best GOAL .70325 (N110 E14; b10 .71288 / b01 .69363) > user target .70 -> the TARGET IS MET; the bar for further progress is .7087
(best + 2 x noise .0027). The b01 direction (train draw 0, test draw 1) carries the deficit (K043, K047).

Bottleneck hypothesis: the remaining error is a DRAW SHIFT in the label-image relation that a model trained on one draw cannot see:
(1) Ceiling/oracle evidence: a model that ALSO saw draw-1 labelled fields gains +.032 on b01 (N106; equal-budget N109 +.015, HLA-DR
    recovers +.123 of +.138) -> the information is in draw-1 images, but the mapping differs between draws (K047).
(2) Held-out SOURCE cells: within-lymph HLA-DR r .44 vs test draw .10 (K051) -> in-draw generalisation is fine; cross-draw is not.
(3) Members share errors (pairwise residual r .86-.96, K049): no readout/loss/robustness change of the same training signal decorrelates
    them (N114-N120 all = an ordinary extra seed). Only representation changes from more in-domain SSL moved the goal (N085, N103, N110).
(4) Label-side: per-draw antibody amounts differ (draw-1 'all' slides used 35 % CD19 antibody; LED119 brightness differs, K049, BSCCM
    paper S1.5); lymph HLA-DR<->CD56 relation differs between draws (K051) -> part of the shift is in the LABELS (biology/staining),
    part in the IMAGES.
So with 2 draws (= 2 donors/isolations) the model sees ONE donor's image->marker map; the cure is more donors/isolations/instruments
with jointly measured LF + markers (external data, user-allowed 2026-12-09), aligned so that donor/batch-specific factors are
separated
from cell-intrinsic ones -- not another loss on the same single draw.
Falsifiers: (a) if adding an external multi-donor LF+marker dataset (S-BIAD452: 3 samples/donors, 9 markers per cell, ImageStream)
in a way that transfers (not the N081 shared trunk) gives zero b01 gain while N109-style draw-mixing gives +.015, the bottleneck is
BSCCM-instrument-specific, not donor diversity; (b) if a donor-held-out split WITHIN S-BIAD452 shows no cross-donor drop (in-donor r ~
cross-donor r), donor shift is not a general phenomenon and BSCCM's shift is a staining/label artefact -> label-side calibration instead.
(c) If the metric itself is the limit: seed noise .0027 vs remaining effects .001-.002 -> single-seed screens can no longer resolve
member-level changes; any next gain must be >= .006 to be visible.

## Update 2026-12-09 (user): target raised to .80 ("we are raising the goal to 0.8"; GOAL.md)
Gap is now .80 - .70325 = .097 (~36 x noise). Known references are far below: both-draw reference (sees draw-1 labels) b01 .7188
(K047), within-lymph oracle r .7 -> .7353 (K049), ImageStream cell-type oracle macro r .814 vs model .596 (N080). So .80 is out of reach
for anything that only sharpens the current per-draw regressors; it needs (i) a measured LABEL-RELIABILITY ceiling per target (if the
achievable r on some targets is < .8 by label noise, .80 is unreachable on this metric and must be said), and (ii) a new signal
(external jointly measured markers, many-donor data) for within-type variation. Step added to the portfolio: ceiling measurement first.
