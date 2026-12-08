# Outsider view (N102): how I would attack GOAL .6967 -> .70 from scratch

Read only: N102 attempts.md + declined.md, N095 attempts.md. All GPU-h are rough; I do not know your step times, so I give
them as "1 run" = one single-member, one-direction training run (assumed ~2-3 GPU-h [unverified]).

## What the record already says
- Ten attempts across modules, knobs and paradigms are flat. Ensembling saturates (+.002/member), seed-averaging is flat,
  and the one real single-model gain (the distilled student, +.0086) disappears inside the ensemble. Together that is how a
  problem looks when the limit is the labels or the draw shift, not the model's capacity or variance.
- The deficit is one direction: b10 .7066, b01 .6869. In the b01 test draw, grp:CD45 scores .881 on 'all' rep1 and .578
  on rep0, which has been diagnosed as a within-slide label artefact. Rough arithmetic: if rep0 behaved like rep1, grp:CD45 in b01
  would go from ~.66 to ~.88, so b01 gains ~.22/11 = +.020 and GOAL gains ~+.010, to about .707. (Pooled Pearson is not additive
  over subsets, so treat this as an order of magnitude.) **One test-label artefact covers the whole gap to .70.** No model
  trained without test-draw data and without position can learn it.
- The second asymmetry is that b01 trains on half the rows. Nobody has yet separated "less training data" from "dirtier test labels".

## Ideas

### 1. Measure the ceiling before modelling again (contradicts the shared assumption)
The shared assumption is that a new training signal from the same two draws can move E8. Test it directly instead of
attempting a sixth module.
- **Learning curve.** Retrain the cheapest E8 family on 25/50/100% of training *FOVs* (subsample whole FOVs, not single
  cells), in both directions. Fit r(n) = r_inf - a*n^-b. If b10 at 50% falls to about .687, the direction gap is caused by data
  volume. If r_inf with the current labels is below .70, nothing learned from these draws will reach it.
- **Ceiling oracles.** These are diagnostic only, never reported as GOAL. On saved E8 test predictions: (a) score after dropping the
  flagged replicate or slides; (b) within-FOV r, with FOV label means removed from both prediction and label; (c) a per-target
  isotonic oracle, which bounds any recalibration gain. If E8 is close to these bounds on 9 of 11 targets, stop
  representation and loss work.
- Gain: 0 directly. It decides whether the next five attempts are worth running at all.
- Cheapest falsifier: the oracles cost 0 GPU-h (CPU minutes). The learning curve is 3 subsample levels x 2 directions = 6 runs,
  about 12-18 GPU-h, and running only b10 at 50% (1 run) already answers most of the question.
- Build: half a day. This is subsampling flags plus a scoring script.

### 2. Fix the labels, not the model: a prediction-blind QC re-base (contradicts the shared assumption)
Write down a label-QC rule that looks only at the fluorescence data, never at predictions. Examples: replicate-level
agreement of the marker distribution against the other replicate, intensity gradient along scan order or position within the
slide, or failure of a pan-leukocyte marker to be uniformly positive. Apply it **identically to the training and test labels
of both draws**. Rep0 of draw 1 is also *training* data for b10, so cleaning it helps the b10 direction too.
- Why it beats the current approach: it is the only lever identified so far that is large enough (~+.010).
- Cost: this is a re-base, so it needs the user's OK first. Report it as a separate series next to the v10 numbers,
  never as progress on the old scale.
- Cheapest falsifier: 0 GPU-h. Define the rule, confirm it flags rep0 and few other slides, then rescore E8 and the controls.
  If the rule also removes a lot of clean-looking data, or the gain is under +.005, drop it.
- Build: about 1 day, most of it on making the rule defensible.

### 3. Train-only nuisance effects: label = g_slide * f(x) + b_FOV + e
Give each training FOV a free offset b_FOV and each slide a gain g_slide, both learned with a shrinkage prior (a random-effects
head). Throw them away at test time; the image model f sees only the cell. This differs from N100, which reweighted the
loss but left FOV artefacts inside the target, and from the offset oracles, which corrected the test set. Here the artefact
variance is taken out of the training target. That matters most where the artefact is structured: draw-1 rep0 CD45 when it is
training data, and the CD19/CD56 FOV clustering above the permutation null.
- Expected gain: +.000 to .004. Zero-mean noise averages out over about 200k cells, so a gain appears only if the artefact is
  structured and large.
- Cheapest falsifier: 1 run on b10 (which trains on the artefact replicate), about 2-3 GPU-h. Kill it if grp:CD45 and CD19
  do not rise by at least .01.
- Build: half a day, an embedding table plus the loss.

### 4. Break "same two draws": supervision from many external donors
Two draws give exactly one sample of a draw shift, and draw invariance cannot be learned from a single sample. Co-train an
auxiliary head on public stain-free WBC imaging-flow data that has CD-marker fluorescence labels across many donors (for
example the ImageStream stain-free sets of Lippeveld et al. 2020 [unverified availability/licence]). Map BSCCM channels to
brightfield (central LEDs) and a darkfield or side-scatter proxy (outer-LED sum) as a second input stem.
- Expected gain: uncertain, about +0 to .01 on b01, mostly for lineage markers (CD3/CD19/CD14/CD16) rather than intensity
  targets such as HLA-DR.
- Cheapest falsifier: zero-shot transfer. Train on the external data only and score the shared markers on both BSCCM
  draws, about 3-5 GPU-h. If r is below about .3 on every marker, the modality gap is too large and the idea dies.
- Build: high, 2-3 days of data wrangling.

### 5. Recalibrate the ensemble per target (cheap, low ceiling)
Pearson penalises any non-linear monotone distortion of the predictions, and averaging members compresses the tails.
Fit a per-target isotonic or spline map on *held-out training-draw FOVs* (inductive) and apply it to the E8 mean.
- Expected gain: +0 to .002. The isotonic oracle in idea 1 bounds this before any work is done.
- Cost: CPU minutes. Build: 1 hour.

### Not proposed
Using other cells of the same test FOV as context at inference. It is transductive, and it would mainly let the model
learn FOV acquisition artefacts that are coupled to the label background.

## Is .70 a meaningful target?
**No, not as an absolute bar.**
- .70 is .0033 above the record, which is 0.36 of the test bootstrap SD (.0092). The 95% CI of the record is roughly
  .679 to .715, so on this test set .6967 and .70 cannot be told apart.
- The between-draw uncertainty is larger and cannot be measured: with n = 2 draws, the direction gap (.020, about 2 bootstrap
  SD) is the only sample of how much the score moves when the draw changes.
- The "> .7021" rule (record + 2x seed SD) is a reasonable test for *model A beats model B on this test set*. It is not
  evidence of reaching .70 in general.
- On present evidence, the gap to .70 is a label artefact rather than a modelling shortfall.

What I would report instead:
1. GOAL per direction, each with an FOV-bootstrap 95% CI, plus the worst direction (b01). The deficit lives there.
2. Delta vs E8 from a **paired** FOV bootstrap on the same cells, with the seed variance added. This is the right test for
   "improved", and its SD is far below .0092.
3. Per-target r next to its estimated ceiling (from the idea-1 oracles or label reliability), i.e. ceiling-normalised r.
4. A labelled sensitivity row: GOAL with the QC-flagged replicate excluded, kept clearly apart from the v10 headline.

If the user wants one number, use "worst-direction GOAL with paired-bootstrap CI vs E8". Replace the bare .70 threshold
with "paired Delta > 0 at 95%".
