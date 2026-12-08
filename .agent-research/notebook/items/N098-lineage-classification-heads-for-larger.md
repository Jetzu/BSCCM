# N098 · Lineage classification heads for larger T/B (all-lineage) separation (user 11-27): per-marker positive-vs-negative heads trained within each source slide vs the regression-output score

type: exp · date: 2026-11-27 · status: done
goal_effect: flat · scale: module · value: void

## Goal
User 11-27 (after fig14/fig15): "make like larger separations here it looks like CD3 and CD19 are not that well separable".
Secondary metric (lineage separability, not GOAL); run under STALL_OVERRIDE while review N095 is open.

## Plan
PRE-REGISTERED 2026-11-27 before results. Hypothesis: lineage separation is weak because MSE regression of rare, dim markers is
dominated by the negative bulk (CD19 r .36); positive-vs-negative classification heads (class-balanced) trained within each source
slide sharpen the positives. Frozen n051_v10_base features, both directions, CPU (n098_lineage_heads.py).
Baseline = the same model's regression outputs, score z(out a) - z(out b) (fig14 method). PRIMARY: T vs B AUROC on the test draw, b10
(39 B vs 89 T; b01 has only 10 B cells -> descriptive). Success = heads beat regression by >= .05 on b10 T vs B AND the mean over all
15 lineage pairs (both directions) rises by >= .02, with slide control |AUROC - .5| <= .1 for every pair. Kill: T vs B gain < .02.
AMENDMENT (user 11-27 "train a classifier head on this", before any N098 result was read): third arm "multiclass" = one 6-lineage multinomial head (n098_multiclass.py), same metric + slide control; descriptive unless its slide control stays within .5 +- .1.
AMENDMENT 2 (user 11-27 "test them on the full ensemble"; written after the single-model heads result (flat: T vs B .921 vs .928 b10,
.728 vs .711 b01) and BEFORE any ensemble dump ran): arm "E8 heads" (n098_ensemble_heads.py) = the same per-marker heads on the frozen
features of every single-marker model of the 8 E8 members (20 dumps via train_lf.py --dump-features, sanity: eval preds = archived),
C fixed 1e-3, z-logits averaged over seeds then over the 8 members. Baseline = E8 regression outputs (T vs B b10 .947, b01 .695, mean
.821). Success = T vs B mean over both directions >= +.05 over E8 regression AND all-pair mean >= +.02, slide control within .5 +- .1.
If it succeeds: add the heads to fine-tuning (GPU, needs its own item) and re-score E8-style ensembles.

## Changes

## Evidence
Jobs (jobs.txt): 1472266 per-marker heads on n051 (CPU); 1472310 multiclass head (CPU); 1472486 20 feature dumps of the E8 members'
single-marker models (GPU; every rebuilt model reproduces its archived eval preds: 19 exact, Cytoland r .99999 / mean |dP| .0008 bf16
noise; dumps at each run dir under /hnvme/workspace/v181bb10-bsccm/runs (features dump, npz)); 1473174 E8 heads (CPU; 1472487 stopped on the over-strict
Cytoland tolerance, check changed to mean|dP|<.01 & r>.9999).
T vs B AUROC (b01 / b10 / mean): n051 regression .711/.928/.819, n051 heads .728/.921/.824, n051 multiclass .678/.877/.778,
E8 regression .695/.947/.821, E8 heads .640/.946/.793. All-pair mean (b01 / b10): n051 regression .882/.916, heads .888/.924,
multiclass .873/.849; E8 regression .894/.929, E8 heads .884/.942. Slide control: heads/regression .35-.69; multiclass up to .726
(source CV macro AUROC .97/.95 but worse on test -> partly learned slide identity). Source within-slide CV AUROC of the CD19 head
.85/.81 (B cells only partly visible in the features). Plot: .agent-research/plots/t-vs-b-auroc_2026-11-29_0839.png

## Outcome
FLAT on every arm (none reaches T vs B +.05 or all-pair +.02; E8 heads T vs B -.028). Classification heads do not add lineage
separation beyond the regression outputs: the outputs already carry what the frozen features contain about B vs T; a larger
separation needs better features (encoder/training signal), not a different head. Secondary metric; GOAL not measured (--void).

## Outputs
n098_*.py, n098_pairs.csv, n098_heads.csv, n098_multiclass_pairs.csv, n098_ensemble_pairs.csv, plot_tb_auroc.csv, dump_runs.txt; feature dumps (20 x features.npz, ~20 GB) in the run dirs on /hnvme, regenerable with n098_dump.sbatch.

## Next
