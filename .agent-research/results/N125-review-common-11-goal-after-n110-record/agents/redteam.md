# N125 diagnosis red-team (Claude, same family as author; Codex unavailable) - 2026-12-09
Claim under test: "bottleneck = draw shift in the label-image relation that a one-draw model cannot see; cure = more donors/isolations
(external LF+marker data) aligned so donor factors separate from intrinsic ones."
Verdict: the claim BREAKS in its specific form. The data fit a simpler account equally well or better: a SLIDE-level LABEL-FUNCTION
shift (the source slide's labels encode a different target function, esp. HLA-DR in lymphocytes), not an image shift and not an
identified donor effect. External ImageStream data cannot supervise the targets that carry the deficit.
All numbers re-computed first-hand from the CSVs named (python3 -I, env.sh) unless marked.

## Findings
1. "Draw shift" is not separable from "slide shift"; the oracle is a SAME-SLIDE oracle. N106/N109 use protocol fov = split-0 fields
   of both draws, evaluated on split-2 = the GOAL cells (notebook/items/N106-*.md l.11,20); each single-marker target is ONE slide per
   draw (results/N113-*/n113_verify_ab.txt: HLA-DR b01 slide [11], b10 [16]; K049). So the +.032 (N106) / +.015 (N109) gain comes
   from labelled fields OF THE TEST SLIDE: staining lot, antibody amount, background model and focus are all seen. It says nothing
   about donors, and a new donor always arrives on new slides. Severity: HIGH (core evidence (1) of the diagnosis is non-diagnostic).
2. Within-draw slide variance >= cross-draw variance. Same draw, same 'all' antibody, two replicates: grp:CD45 b01 r .881 (rep1,
   n 1242) vs .578 (rep0, n 1565); b10 (one slide) .779 (results/N066-*/n066_perslide.csv). The within-draw replicate gap (.30) is
   2.5x the cross-draw gap of the pooled target (.779-.660 = .12). Under "draw shift" replicates of one draw should agree. Severity: HIGH.
3. "2 draws = 2 donors" is unsupported: K002 "no donor IDs (2 batches)" (N001 audit.txt). The donor framing of the cure is
   [unverified]; draws could be the same donor, then "donor-specific factors" do not exist in BSCCM at all. Severity: MEDIUM.
4. The HLA-DR gap is a LABEL-function difference, not something the images hide. Cross-draw, the inductive (draw-0-trained) model's
   CD19 head tracks the draw-1 HLA-DR label within lymph at r .37 while its HLA-DR head gives .18; on draw 0 the same CD19-head
   coupling is .25 and the CD56 relation is .03 vs -.42 on draw 1 (results/N119-*/probe/n119_hladr_mechanism.csv). B-cell identity IS
   in the representation and transfers across draws (CD19 within-lymph b01 .45-.49, n119_ref_within_lymph.csv: n051 .445, n110 .486).
   Even training on the draw-0 test slide itself reaches only .22/.31 within-lymph HLA-DR on draw 0 (n106_ref_fov_s0/s1) vs .65 on
   draw 1. The draw-0 HLA-DR slide's lymph labels carry little B/T structure (staining/antibody; cf. 35 % CD19 antibody on draw-1 'all',
   K049). A model "cannot see" it because the source LABELS do not contain it, so no representation change on the source, and no
   unlabelled/other-instrument data, can teach the draw-1 mapping. Severity: HIGH.
5. Asymmetry contradicts a generic draw/donor shift. Both-draw reference minus inductive single (results/N106-*/n106_scores.csv):
   b01 +.0596 vs b10 +.0116 (seed 0 alone +.052 / +.014). A symmetric donor shift predicts similar gains both ways. K028 (N039, v5)
   saw the same: .034 cost b01, none b10. Severity: MEDIUM.
6. The equal-budget evidence is inconclusive by its own pre-registration and dominated by two noisy targets. N109 dM = +.0147
   (bootstrap 95 % [-.0023, +.0346], P(dM<=0) = .045, n109_boot.csv, 1000 test-field resamples, train-seed variance NOT included);
   pre-registered rule: >= +.02 "labels carry gap", <= +.005 "volume" (n109_score.py l.1-3) -> neither. Per target, HLA-DR +.123 and
   CD123 -.127 nearly cancel; CD123 swings with the training mixture (b10 ref-single -.177, b01 +.170) -> a 1-slide, rare-positive
   target that moves +-.17 with composition. HLA-DR+CD123 = 44 % of the summed reference gain dR (.599, n109_per_target.csv).
   Severity: MEDIUM.
7. The draw "deficit" is a net of opposite-signed slide effects. E8 b10-b01 per target (n106_scores.csv): grp:CD45 +.122,
   grp:CD16 +.089, HLA-DR +.072, CD3 +.038 but CD45 -.098 and CD56 -.090 (b01 BETTER); sum +.217, mean +.0197. Draw 1 is not
   uniformly harder; specific test slides are. Severity: MEDIUM.
8. Shared member errors (residual r .86-.96, n113_resid_corr.txt) are predicted equally by unlearnable per-slide label error; they do
   not discriminate the draw-shift hypothesis from label noise (K043: FOV residual clustering CD19 +.43-.46, CD56 +.29 above null).
   Severity: LOW (evidence (3) is neutral, not supportive).
9. External data cannot reach the deficit targets. S-BIAD452 markers: CD15, Siglec8, CD14, CD19, CD3, CD45, CD4, CD56, CD8
   (results/N080-*/n080_eval_marker.csv) - NO HLA-DR, CD123, CD16. Those three carry HLA-DR .072 + grp:CD16 .089 + CD123 .025 =
   .186 of the .217 summed b10-b01 gap (finding 7; grp:CD16 assumed CD16-driven [unverified]). Cross-donor decoding in S-BIAD452 is
   mostly type (within-type r .15-.20, type oracle .814; n080_eval_summary.csv); labels image-derived for all donors (N080 item l.60);
   only 3 donors; the one transfer try N081 = -.0057 (goal_summary.csv, 1 seed, ~2x noise .0027). Expected gain from ImageStream on
   b01: ~0 for HLA-DR/CD123/CD16; at most a lineage prior the model already has (finding 4). Severity: HIGH for the proposed cure.
10. Calibration (K048): test slides are flat-field calibrated from their own background; removing it costs -.0068 (HLA-DR b10 -.068).
   An image-side cross-slide difference therefore exists and is ALREADY handled per slide, which leaves a label-side residual as the
   remaining shift. Not an alternative explanation on its own. Severity: LOW.
Not found: ensemble saturation explains the stall (K039 already known), but it is not an alternative to the bottleneck; metric
domination by a few targets is real (findings 6-7) but bounded: the bar needs +.0055 GOAL = +.121 summed r across 22 target-directions.

## Ideas
I1. Same-slide vs other-slide oracle split (the test the diagnosis needs). Mechanism: rerun the N106 reference EXCLUDING all
   split-0 fields of the test slides (draw-1 labels only from slides not scored: other single-antibody slides + 'all' rep1 when scoring
   rep0, and vice versa). Why: separates "seeing the draw" from "seeing the test slide" (findings 1-2). Expected gain: 0 (diagnostic);
   if the gain vanishes, the external-donor programme is dead. Zero-GPU pre-check: score frozen N106/N109 predictions per 'all'
   replicate (grp:CD45 gain on rep0 vs rep1). Falsifier: 2 runs x ~3 GPU-h [unverified runtime] = ~6 GPU-h. Build: 0.5 day.
I2. Image-free co-expression prior for HLA-DR (allowed: learned prior from external jointly measured data). Mechanism: fit
   E[HLA-DR | CD19, CD3, CD56, CD14, CD16, CD45] on a public flow/CITE-seq PBMC protein panel, apply to frozen ensemble head outputs
   as an extra stacked feature (weight chosen on source OOF). Why: the B/T identity is in the representation (finding 4); what is
   missing is the label function, and it is instrument-free. Expected gain: HLA-DR b01 within-lymph .10->.4 => b01 HLA-DR r +.05-.10
   (K049 test-fitted ridge ceiling .45->.56) => GOAL +.002-.005; risk: b10 HLA-DR drops as in N120 (.24->.15) because draw-0 labels
   disagree. Falsifier: 0 GPU-h (CPU on frozen predictions). Build: 1 day (dataset choice + ridge).
I3. Run the diagnosis's own falsifier (b) BEFORE any S-BIAD452 pipeline: in-donor vs cross-donor r in S-BIAD452 on the 6 shared
   markers. Why: if in-donor ~ cross-donor, donor shift is not general and BSCCM's gap is slide/label-side (findings 2,4). Expected
   gain: 0 (decision value; saves the external-data build). Falsifier: 3-6 short runs x 5-9 min (N080 item l.40) ~0.5 GPU-h. Build: 2 h.
I4. Slide-random-effect evaluation report (not a GOAL change): decompose each target's error into per-slide offset/scale vs within-
   slide r (K043 half-FOV-mean -> .7005). Why: quantifies how much of the b01 deficit is unlearnable slide label error, i.e. the true
   reachable ceiling. Expected gain: 0; prevents chasing an unreachable .7087. Falsifier: 0 GPU-h. Build: 2 h.

## Addendum: target raised to .80 (gap .097 from .70325)
11. Draw shift can explain at most ~.018 of the .097 gap. The strongest "draw shift removed" evidence is the same-slide both-draw
   oracle (finding 1; it also removes slide shift, so this bound is generous). Best value of ANY arm per target x direction in
   results/N106-*/n106_scores.csv (E8, both-draw reference 2-seed and seed 0, inductive single) gives a cell-wise best-of-arms GOAL
   of .7208, i.e. +.0176 over .70325. Reaching .80 from there needs +1.74 summed r over the 22 target-directions (+.079 every cell).
   Targets that stay far below .80 even when the model is trained on labelled fields of the test slide: CD19 .359/.364,
   HLA-DR .581/.576, CD56 .620/.500, CD123 .630/.628, grp:CD45 b01 .709 (b01/b10). CD19 ~.36 under every arm, including the
   same-slide oracle; K028 within-FOV scoring lifts CD19 only to .48/.63 (v5). Severity: HIGH. About 80 % of the new gap is NOT draw
   shift. What caps the metric is the within-slide label/biology limit, and the diagnosis's cure (more donors) does not act on it.
   So the diagnosis's own step (i) should be the hard gate: with these numbers, .80 looks out of reach on this metric unless
   single-marker label reliability (CD19, HLA-DR, CD56, CD123) is shown to exceed ~.85. [The reliability ceiling has not been measured.
   K050's split-half >= .9996 shares crop signal and does not inform it.]
I5. Label-reliability ceiling per single target (0 GPU-h, 0.5 day). Measure it from replicate structure that does not share pixels,
   e.g. the CD19 signal of the same cells in the 'all' slides' spectral group vs the single-antibody slide (distribution-level), or
   adjacent-FOV duplicate cells if any exist. Then r_max = sqrt(reliability). If r_max for CD19 is < ~.6, state that .80 is unreachable
   on the current metric.
