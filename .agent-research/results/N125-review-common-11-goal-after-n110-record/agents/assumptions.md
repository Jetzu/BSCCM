# N125 assumption breaker (Claude subagent, 2026-12-09; read-only except this file)

Question: which assumptions of the BSCCM LF -> marker project could be wrong, and what is the cheapest test that would overturn each?
Plus a pre-mortem for the user direction "optimal alignment of markers and label-free images using all available datasets".

New CPU check run for this report (cmd A), on `/p/scratch/hai_1421/bsccm/targets_v5cx_v10.npz`
(`source env.sh; python -I`, per target x draw: n, test n, slides, mean/sd/q99, censored fraction; per 'all' slide for the pooled groups):
- Every single-marker target has exactly ONE slide per draw (slides 3/6 CD19, 16/11 HLA-DR, 18/15 CD3, ...). Draw, slide, staining session
  and donor are therefore fully confounded for 8 of the 11 GOAL targets.
- Draw 1 vs draw 0 label shapes differ: CD19 sd .36 vs .52, q99 1.02 vs 2.22; HLA-DR q99 3.06 vs 4.21; CD3 censored .43 vs .09.
- The two draw-1 'all' replicate slides (13 = rep1, 14 = rep0; SAME draw, presumably same donor) differ as much as the two draws:
  grp:CD45 censored .32 vs .04, sd .73 vs 1.22 (draw-0 'all' .10 / .98); grp:CD16 censored .03 vs .13, sd 1.16 vs .76;
  grp:CD3/19/56 mean +.14 vs -.16. The GOAL pools both replicates into one Pearson r per target (`scripts/train_lf.py:667`,
  `pearson(P[v,j], Yt[v,j])` over all test-draw cells), so slide offsets that LF cannot see count as model error.
- Draw-0 pooled targets are mostly cell type: eta^2 of the 3-class gate = .91 grp:CD16, .76 grp:CD45, .70 grp:CD3/19/56 (9,432 gated cells).

## Assumptions

| # | Assumption | Evidence for / against | Cheapest overturning test (cost) |
|---|---|---|---|
| A1 | "Draw = donor": the b01 deficit is a DONOR shift that more donors/isolations would fix (diagnosis.md) | For: N106 +.032 / N109 +.015 when draw-1 fields are seen (K047). Against: the two draw-1 'all' replicates differ as much as the draws (cmd A); the same model scores grp:CD45 .881 on rep1 vs .578 on rep0 inside one draw (K043); 1 slide per marker per draw (cmd A) -> donor is not separable from slide/staining | CPU, <1 h: E14 test predictions, per-slide r and per-slide offset for the 3 pooled targets on slides 13/14 vs slide 8. Then a frozen-feature ridge fitted on draw-1 rep0 cells and scored on rep1 (cross-slide, same draw) vs on held-out rep0 fields (in-slide). If cross-slide loses most of the in-slide gain, the "draw shift" is a slide/staining effect, and external donors cannot fix it |
| A2 | The N106/N109 oracle shows that the information is in draw-1 IMAGES (diagnosis (1)) | Against: the oracle trained on split-0 fields of the SAME test slide (one slide per marker per draw, cmd A). It also learns that slide's staining, antibody dose (35 % CD19 antibody on draw-1 'all' slides, K049), LED119 brightness and flat field. Its gain is in-slide calibration plus biology, not separated | GPU, ~4 GPU-h (ResNet-50 at the N109 budget, 2 seeds): the N109 mixture with draw-1 supervision restricted to 'all' rep0. Score the pooled targets on rep1 only. Gain ~0 means A2 is wrong |
| A3 | External LF+marker data carries transferable WITHIN-type marker information | Against: S-BIAD452 within-type r .15-.20 and type oracle .814 (K046); on BSCCM a cell-type-only predictor gets .7299 vs model .7372 (K045); shared trunk -.0057 (N081); an aligned Giemsa<->LF space holds little marker information (K035) | CPU, <1 h, reusing N080 sandbox outputs: donor-held-out within-lymphocyte HLA-DR and CD19-vs-CD3 AUROC from BF/SSC. If within-lymph HLA-DR r is <= .2 there, external images cannot teach the missing B-vs-T routing (K051) |
| A4 | Both draws' labels measure the same quantity on the same scale | Against: CD19 q99 1.02 vs 2.22, CD3 censoring .43 vs .09, HLA-DR q99 3.06 vs 4.21 (cmd A); 35 % CD19 antibody (K049); draw-1 HLA-DR<->CD56 relation (K051). For: v10 positives separable, d' 5-9 (K034) | CPU, minutes: per draw, the fraction of label-positive cells (authors' gates) inside LF-predicted lymphocytes for CD19 and CD3, against each other and the draw-0 'all' gates. A strongly different B:T ratio, or positives that do not add up, means the label scale is the limit, not the model |
| A5 | The GOAL (pooled r, 2 directions, noise .0027) measures generalisation to a NEW isolation | Against: noise is seed SD only (n051_noise_v10.json), and slide/isolation sampling variance is unestimated with N = 2. b10-b01 = .019 (K052), 7 x noise. Pooled r penalises rep0/rep1 offsets (cmd A) | CPU, <1 h: re-score E14 with the slide as the bootstrap unit and with within-slide r averaged over slides. If within-slide r exceeds pooled r by more than .006, part of the "gap" is metric construction |
| A6 | Only representation (longer/bigger in-domain SSL) moves the goal | For: N085, N103, N110 (B400 .6834 > L .6802, K052). Unknown: whether SSL helps by slide-invariance or by better morphology | CPU, <1 h: slide-ID linear probe on the unstained slides (17 vs 19: same draw, different replicate; 2 vs 17/19: across draws) with B200 vs B400 features. If B400 lowers cross-draw separability more than within-draw, SSL is buying invariance and invariance is the lever |
| A7 | Per-slide flat-field calibration of new slides is benign | K048: swapping in source-draw calibration costs -.0068. Not yet ruled on | Already measured. Needs a user ruling, not a test |
| A8 | External datasets are inductive-clean | BSCCM-coherent (566 single-LED images) probably images the same BSCCM slides [unverified]. Its draw-1 images would put test-draw images into training, against declined.md | Metadata only, minutes: map the coherent image IDs to `slide_names` before any use |

## Pre-mortem: three months from now, "optimal LF<->marker alignment with external data" has failed. Why?

1. Instrument gap, no shared physics. The external sets do not share BSCCM's 23-LED optics: ImageStream BF/SSC 60x, FACSDiscover
   LightLoss/FSC/SSC 104x65 px, Zeiss CD7 BF/oblique/phase-gradient (data_scout_1209.md). The only content they share with BSCCM is cell
   type, which BSCCM models already decode (.7299 type-only vs .7372, K045). The external gain stays <= noise, as for the N081 shared trunk (-.0057).
2. Wrong bottleneck. The b01 deficit is a SLIDE/staining effect: 1 slide per marker, 35 % CD19 antibody, rep0/rep1 censoring .04 vs .32
   (cmd A, K049). More donors teach donor invariance, but the test slide's label scale stays unseen. The GOAL stays at .703 while external
   donor-held-out numbers look fine.
3. Metric resolution. Remaining effects are .001-.006 (K049, K053), and only 2 isolations exist. Any external-data gain stays inside the slide-level
   uncertainty, which nobody estimated. Months go into effects that the GOAL cannot resolve (diagnosis (c)).
4. Data logistics. Cleanet has ~5-10k imaged cells per sample and 1 healthy PBMC sample. S-BIAD505 is one 26 GB .czi with unstated
   donors that needs segmentation. S-BIAD452 has 3 donors (data_scout_1209.md). Format work (.cvw, czi, multi-page TIFF) eats the quarter, and too few donors arrive to learn donor invariance.
5. Constraint creep. Image-space alignment methods (OT/DANN-style, K018, K035) want test-draw images. The inductive rule forbids them,
   and inductive variants were flat before (N010/N011/N020/N056).

## Ideas

I1. Align in MARKER space, not image space: a learned external co-expression prior as the readout for HLA-DR / grp:CD45.
- Mechanism: on S-BIAD452 / Cleanet (9 or 26 markers per cell), fit E[HLA-DR | CD19, CD3, CD56, CD14, CD16, CD45] on rank-normalised
  values. Apply it to E14's predicted outputs and blend with the HLA-DR head. Markers are instrument-free, so the optics gap (pre-mortem 1) disappears.
- Why it moves the bottleneck: K051 shows that the inductive CD19 head tracks draw-1 HLA-DR better (.37) than the HLA-DR head (.18). N114/N120 fitted this
  routing on draw-0 BSCCM, whose relation differs (b10 .24 -> .15). An out-of-BSCCM, multi-donor prior is draw-agnostic.
  Learned priors from external data are allowed (declined.md).
- Expected gain: within-lymph HLA-DR r .5 -> GOAL .7065, r .7 -> .7353 (K049 oracle). A realistic r of .3-.4 gives +.002-.005.
- Cheapest falsifier: 0 GPU-h, CPU <1 h on existing E14 predictions. Kill if within-lymph HLA-DR stays below .2 on both directions or the GOAL does not move.
- Build cost: ~1 day.

I2. Slide-vs-donor decomposition before buying any external data (A1/A2).
- Mechanism: cross-replicate oracle (rep0 -> rep1 within draw 1) vs in-slide oracle.
- Why it matters: it decides whether external donors or slide/label calibration is the lever. Each makes the other branch of the portfolio worthless.
- Expected gain: 0 directly. It saves the quarter in pre-mortem 2.
- Cheapest falsifier: CPU frozen-feature probe <1 h. GPU version ~4 GPU-h. Donor shift is supported only if cross-slide recovers >= half of N109's +.015.
- Build cost: hours.

I3. Multi-domain SSL with external label-free images (extends the only lever that moved, A6).
- Mechanism: add S-BIAD505 BF/oblique/phase-gradient crops and BSCCM source-draw images to the ConvNeXt-B SSL, so the encoder learns acquisition invariance. Labels are untouched.
- Why it moves the bottleneck: SSL length moved the GOAL (B400 .6834 vs B200, K052). If the gain came from invariance (A6 test), more
  acquisition diversity should add to it.
- Expected gain: +.003-.006 at best. Optics mismatch may make the extra data irrelevant.
- Cheapest falsifier: CPU slide-ID probe first (A6). Then 1 SSL run plus 1 fine-tune, cost like the N103 ConvNeXt-B 200-ep SSL [GPU-h unverified]. Kill if the single model is not > .6834 + .0054.
- Build cost: 2-3 days (segmentation of S-BIAD505).

I4. Within-slide-rank / slide-offset-aware target for the pooled groups (A5).
- Mechanism: train and score pooled groups with per-slide centring, as a reported secondary metric.
- Why: rep0/rep1 offsets (+.14/-.16, cmd A) are unlearnable from LF and inflate the error.
- Expected gain: the metric changes, so it is a re-base, not progress. It needs a user ruling.
- Cheapest falsifier: CPU re-score, minutes.
- Build cost: hours.

## Addendum (coordinator 2026-12-09): is GOAL .80 reachable on this metric?

Short answer: not on the current labels and metric. Every measured upper reference, including ones that break the inductive rule, sits at .70-.74.
.80 needs the label or metric assumptions to change, not a better model.

Arithmetic (E12 per target, mean of b10/b01, `results/N113-*/n113_per_target.csv`):
- Per target now: CD45 .78, CD123 .63, CD19 .37, CD56 .54, CD14 .84, CD16 .90, HLA-DR .49, CD3 .80, grp:CD3/19/56 .81, grp:CD45 .72, grp:CD16 .83.
- Sum now 7.74 (= 11 x .70325). The .80 target needs 8.80, i.e. +1.06 of summed r.
- Even if all 7 strong targets reached .92, which beats every reference, they add +.76. The four weak targets (CD19, CD56, HLA-DR, CD123) would then
  still need +.075 each. A realistic split needs CD19 .37 -> ~.6 and HLA-DR .49 -> ~.7.

Upper references already measured (none reach .80):

| Reference | GOAL | Source |
|---|---|---|
| Both-draw model trained on the test slides' own fields (not inductive) | b01 .7188, b10 .6983 (mean ~.709) | `results/N106-*/n106_scores.csv` |
| Same reference, CD19 | .35 / .32, lower than inductive | `results/N106-*/n106_scores.csv` |
| Within-FOV scoring (v5 era) | .7211 | K028 |
| Within-lymph HLA-DR oracle at r .7 | .7353 | `n113_lymph_ceiling.csv`, K049 |
| Type oracle (other dataset, joint labels, ImageStream) | .814 | K046; not transferable here |

The CD19 result says the cap is label- or slide-side: even seeing that slide's labels does not lift CD19.

### Per-target noise ceiling: cheapest way to measure it

Ceiling: r_max = sqrt(label reliability).

- **Why the obvious estimates fail.** Checkerboard split-half reliability (>= .9996, K050) shares crop-level signal and cannot measure it.
  The authors' unmixed values are not computed for unstained cells: `bsccm_sm.parquet` `*_single_antibody_model_unmixed` has n = 0 on
  unstained slides in both draws (checked: `python -I` merge of `bsccm_sm` and `bsccm_index`, unstained rows all NaN).
- **(a) Null-label variance, CPU < 1 day.** Re-apply the same per-cell extraction to the 3 unstained slides (2, 17, 19). That is the raw minus background
  `Fluor_*_total_raw` / `Fluor_*_background` channels, the per-marker spectral projection and the v10 cofactor/detrend.
  - rel_t ~= 1 - var(null label) / var(stained label), per marker x draw.
  - Background-model error (K041/K043) is the dominant noise, and unstained cells carry exactly that error.
- **(b) Free lower bound, minutes.** r between two label extractions of the same cells (v10 vs v8 per-cell background vs N121 tight
  aperture) per target. K031 already gives r(v8, v5) CD19 .53/.69, so the CD19 ceiling may lie near sqrt(.5-.7) = .73-.84 on this label family. Errors are not independent, so this is only a bound.
- **(c) Metric decomposition, CPU minutes.** Within-slide vs pooled r on the draw-1 'all' replicates (cmd A offsets).

### Assumptions that must change for +.10 (each needs a user ruling, since each re-bases the metric)

- **B1. Labels.** Accept a different, more reliable label extraction for CD19/CD56/HLA-DR. Per-cell or local background was tried (v8, N121) and failed the
  pre-registered QC, so a new QC criterion would be needed (K031, K050).
- **B2. Metric unit.** Per-slide-centred or within-slide r for the pooled groups (A5/I4). This removes the rep0/rep1 offsets (+.14/-.16, cmd A).
  It is worth up to the within-FOV gap (.7211 vs .6527 in the v5 era, K028), but only partly legitimately.
- **B3. Test-slide calibration.** Allow transductive test-slide calibration of labels or images. That breaks the inductive rule
  (declined.md), and even full in-slide supervision only reaches ~.71 (N106).
- **B4. Target set.** Drop or replace targets whose label reliability is measured to be below ~.64 (ceiling < .8). CD19 is the candidate.
  This is a re-base, not progress.
- **B5. Joint labels.** Use external jointly labelled cells (Cleanet, S-BIAD452) as the evaluation. That changes the GOAL to a different dataset, where a type oracle alone reaches .814 (K046).

Recommendation: measure (a) + (b) before any GPU spend. If sqrt(rel) averaged over the 11 targets is < .80, the .80 target is
unreachable by construction on v10 common-11, and the user should choose among B1-B5.
