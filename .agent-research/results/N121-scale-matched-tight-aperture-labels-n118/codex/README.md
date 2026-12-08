# N121 scale-matched tight-aperture BSCCM labels

**The sample missed the preregistered bar. CD56 and CD3 passed in both draws, for 2 of 4 markers against the required 3 of 4.** All eight marker/draw comparisons met the FOV-share and split-half thresholds. Draw-1 separation missed the allowed AUROC loss for CD19 (−.1041) and HLA-DR (−.0456). The preregistered consequence is to close the tight-aperture label candidate. [N121 plan](../../../notebook/items/N121-scale-matched-tight-aperture-labels-n118.md#L7) · [Decision](sample/qc_decision.csv)

## Extraction and reproduction

The only extraction-method change from N118 divides the background-subtracted sum by `π × 64² = 12,867.9635` immediately after integration, for the full aperture and both full-area-equivalent checkerboard halves in both offset arms. Spectra, fixed L1 weights, floors and the asinh cofactors therefore operate in the authors’ crop-average units. The phase mask, local annulus, shading correction, spectra and solver recipes, and label normalization follow N118. The fit uses the registered full signal on the same clean split-0 calibration cohort. [Area constant](n121_extract.py#L21) · [Scale conversion](n121_extract.py#L92) · [N118 method](../../N118-lf-fluorescence-registration-audit-regis/codex/README.md#L30)

The run used the N118 registration table with 132 translations on 22 slides and the N118 88,000-row calibration array. The manifest matches N118’s row and calibration hashes, registration hash, and input identities. All 18,920 exported row IDs, masks and geometry match N118 exactly. The 18,907 valid masks had slide-median aperture areas of 3,049–3,780 pixels. The other 13 failed the phase-core check. [Registration](../../N118-lf-fluorescence-registration-audit-regis/codex/registration.csv) · [Calibration](../../N118-lf-fluorescence-registration-audit-regis/codex/calibration_rows.npy) · [Manifest](sample/chunks/manifest.json) · [Coverage](sample/qc_coverage.csv)

Run from this directory. The extraction uses 48 single-threaded CPU workers because the crops are independent. The sample took 12.3 seconds on this host. QC reads saved model predictions and takes about 2.6 seconds.

```bash
PY=/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python
old=../../N118-lf-fluorescence-registration-audit-regis/codex
n121_tmp=$(mktemp -d /tmp/n121_sample_XXXXXXXX)
export TMPDIR="$n121_tmp" XDG_CACHE_HOME="$n121_tmp/cache"
taskset -c 0-47 "$PY" -B n121_extract.py --sample --workers 48 \
    --registration "$old/registration.csv" --calibration "$old/calibration_rows.npy" \
    --out "$n121_tmp/sample"
mkdir -p sample/chunks
cp "$n121_tmp"/sample/{labels.npz,spectra.csv,normalization.csv} sample/
cp "$n121_tmp/sample/chunks/manifest.json" sample/chunks/
taskset -c 0-47 "$PY" -B n121_qc.py --labels sample/labels.npz --out sample
find "$n121_tmp/sample/chunks" -maxdepth 1 -type f -name '*.npz' -delete
```

The prepared batch script covers the full 412,941-row pack. It uses one node on `preempt_cpu`, 48 CPU workers and six hours. Create `full/` before any future submission so SLURM can open its log. The wrapper receives an early wall-time signal. Completed compressed chunks in `full/chunks/` survive interruption and are reused when the inputs, source and manifest agree. Local SIGTERM testing preserved 264 chunks, returned status 143, and resumed the remaining 154 with byte-identical final labels, spectra and normalization. Shell syntax passed. The full pack, scheduler behavior, full-run wall time and full-run resource usage remain untested. [Batch script](n121_full.sbatch) · [Chunk reuse](n121_extract.py#L317) · [SIGTERM handling](n121_extract.py#L387)

## Primary QC

The paired comparisons use split-2 GOAL rows with valid labels for both methods. FOV share is the cell-weighted fraction of label variance between slide/FOV groups. For separation, the released positive examples are compared with unselected cells in the fixed N113 predicted-lymphocyte stratum. The separation samples were as small as 15 released-positive cells in draw 1 for both CD19 and HLA-DR. The reliability estimate is `2r/(1+r)` from the two checkerboard label halves and measures agreement between neighboring pixels from the same crop. The decision uses the registered labels and the three preregistered thresholds. [QC implementation](n121_qc.py#L245) · [Metrics](sample/qc_metrics.csv) · [Separation counts](sample/qc_separation.csv) · [Reliability](sample/qc_reliability.csv)

| Draw | Marker | Paired n | FOV share v10 → registered | AUROC v10 → registered | Spearman–Brown | Pass |
| --- | --- | ---: | --- | --- | ---: | --- |
| 0 | CD19 | 1,299 | .6081 → .2921 | .7239 → .7505 | .999933 | Yes |
| 0 | CD56 | 1,500 | .4222 → .2563 | .9840 → .9821 | .999863 | Yes |
| 0 | HLA-DR | 2,271 | .1848 → .1836 | 1.0000 → 1.0000 | .999977 | Yes |
| 0 | CD3 | 629 | .2549 → .2091 | .9906 → .9859 | .999991 | Yes |
| 1 | CD19 | 722 | .4732 → .1644 | .6333 → .5292 | .999661 | No |
| 1 | CD56 | 2,107 | .3614 → .1454 | .9701 → .9652 | .999862 | Yes |
| 1 | HLA-DR | 3,416 | .2563 → .1148 | 1.0000 → .9544 | .999632 | No |
| 1 | CD3 | 2,968 | .1502 → .1328 | .9944 → .9973 | .999985 | Yes |

## Unit checks

For each of the four sampled single markers in each draw, **100% of paired GOAL cells had `|x / cofactor| < 1` under both N121 and v10**. The v10 input is the released unmixed column, checked against the archive’s stored asinh value. N121 uses the full registered unmixed amplitude after its fitted floor. All four single-marker cofactors are 500. CD45, CD123, CD14 and CD16 single-stain cells belong to the extraction’s calibration cohort and fall outside these split-2 sample panels. [Unit fractions](sample/qc_units.csv) · [Unit check code](n121_qc.py#L146)

For the ratio check, “bright” means at or above the median released unmixed value among released-positive GOAL cells for that marker and draw. This threshold is used only for the unit diagnostic. Channel comparisons use the same channel in the numerator and denominator. The released `Fluor_<ch>_shading_corrected` already subtracts the LOWESS background. The dominant channel is the largest component of the fitted calibration spectrum. The CSV includes all six channels, exclusions for zero or nonfinite denominators, and both quartiles. The table gives p05 / median / p95. [Ratio definitions](n121_qc.py#L135) · [Released shading convention](../../N064-noise-ceiling-bracket-for-the-v10-goal-p/codex/n064_ceiling.py#L389) · [All ratios](sample/qc_bright_ratios.csv)

| Draw | Marker | Bright n | Dominant channel | Channel ratio | Unmixed ratio |
| --- | --- | ---: | --- | --- | --- |
| 0 | CD19 | 65 | 500–550 | .025 / .057 / .869 | .027 / .048 / .736 |
| 0 | CD56 | 10 | 500–550 | .517 / .783 / 1.003 | .528 / .636 / .737 |
| 0 | HLA-DR | 273 | 426–446 | .388 / .713 / 1.043 | .272 / .440 / .592 |
| 0 | CD3 | 50 | 500–550 | .466 / .743 / .909 | .531 / .687 / .795 |
| 1 | CD19 | 35 | 500–550 | .055 / .066 / .598 | .048 / .064 / .546 |
| 1 | CD56 | 48 | 500–550 | .442 / .770 / .954 | .526 / .748 / .936 |
| 1 | HLA-DR | 82 | 426–446 | .110 / .737 / .912 | .041 / .204 / .332 |
| 1 | CD3 | 215 | 500–550 | .601 / .767 / .871 | .711 / .859 / .971 |

The CD19 median is about 5–7% of the released signal in both comparisons. For draw-1 HLA-DR the channel median is .737 and the unmixed median is .204. Using the same unit convention leaves differences due to the aperture, background estimate and unmixing. The sample does not isolate those contributions. The unstained MAD cofactor remains at `1e-6` for pooled CD16 in both draws and pooled CD123/HLA-DR/CD14 in draw 0. [Normalization fit](sample/normalization.csv)

## Secondary QC

Triples are **v10 / registered / sign-reversed**, on the same paired cells for every arm. Within-FOV Pearson correlates FOV-centered values. Within-FOV Spearman correlates draw-level average ranks after FOV centering, following the N118 rank audit. All-19 predictions are frozen from models trained on v10 labels. The sign reversal shifts the aperture only a few pixels relative to its width, and both offset arms gave similar correlations in most comparisons. [N113 recipe](../../N113-review-common-11-goal-after-6-flat-attem/n113_diag.py#L18) · [N118 rank convention](../../N118-lf-fluorescence-registration-audit-regis/n118_spearman_check.py#L22) · [All scopes and targets](sample/qc_metrics.csv)

| Draw | Marker | Pooled Pearson | Within-FOV Pearson | Pooled Spearman | Within-FOV Spearman |
| --- | --- | --- | --- | --- | --- |
| 0 | CD19 | .390/.612/.601 | .586/.623/.610 | .067/.180/.154 | .231/.168/.140 |
| 0 | CD56 | .488/.566/.573 | .578/.572/.580 | .428/.744/.739 | .601/.732/.728 |
| 0 | HLA-DR | .527/.516/.518 | .518/.505/.506 | .628/.681/.681 | .648/.679/.679 |
| 0 | CD3 | .822/.835/.835 | .843/.844/.843 | .417/.580/.569 | .602/.617/.608 |
| 1 | CD19 | .409/.393/.364 | .570/.421/.391 | .166/−.194/−.228 | .299/−.167/−.202 |
| 1 | CD56 | .576/.710/.727 | .663/.717/.734 | .261/.609/.602 | .447/.609/.597 |
| 1 | HLA-DR | .448/.412/.402 | .490/.416/.405 | .515/.623/.620 | .560/.626/.623 |
| 1 | CD3 | .769/.778/.780 | .778/.781/.782 | .491/.574/.556 | .636/.605/.586 |

## Files and verification

- [n121_register.py](n121_register.py) is byte-identical to N118. [n121_extract.py](n121_extract.py) adds the area conversion, sample audit arrays and SIGTERM handling. [n121_qc.py](n121_qc.py) implements the preregistered decision, units and correlation checks. [n121_full.sbatch](n121_full.sbatch) runs the full extraction through the preemption wrapper. These are standalone integration units. The existing project tree needs no edits.
- [sample/labels.npz](sample/labels.npz) contains `Y[row, arm, aperture_sample, target]` in registered and reversed order with full/even/odd aperture samples, paired row metadata, masks, and geometry. The sample-only arrays `registered_full_signal` and `registered_full_unmixed` hold shaded channel values and unmixed amplitudes before flooring and asinh. [sample/spectra.csv](sample/spectra.csv), [sample/normalization.csv](sample/normalization.csv), the seven [QC CSVs](sample/) and [sample/chunks/manifest.json](sample/chunks/manifest.json) complete the sample output. Pixel shards were removed after QC and verification.
- Input identity, both-arm/three-aperture scaling on 168 crops and sample metadata were checked against N118. The unit test also reproduced the released shading-corrected channels from `total_raw − background_lowess` and the existing shading factor. The primary QC numbers matched independent pandas, SciPy and scikit-learn calculations. The frozen v10 Pearson scores for the eight primary marker/draw pairs matched N113 within `3e-15`. All execution used CPU on this host. Full extraction, training and SLURM submission remain outside the verified sample.
