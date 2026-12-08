# N118 registered tight-aperture BSCCM labels

**Sample verdict: 0 of 4 markers passed in both draws.** The preregistered bar is 3 of 4. FOV variance share fell in 6 of 8 marker/draw comparisons, and registered Pearson improved by at least .03 in 4 of 8. In all four improvements, the sign-reversed offsets also cleared .03. The audit therefore gives no basis for attributing those gains specifically to registration. A GOAL re-base requires a user ruling. [N118 preregistration](../../../notebook/items/N118-lf-fluorescence-registration-audit-regis.md#L15) · [Decision CSV](sample/qc_decision.csv)

## Run

Run from this directory. The sample used 48 cores of the local CPU allocation, with one numerical thread per process. The image passes parallelize across crop batches. QC reads saved predictions and runs on CPU. Use an allocation of 48 cores for a future full pass and set CPU affinity to the allocation's actual cores. All data inputs are read-only.

```bash
PY=/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python
export TMPDIR=/tmp/n118_sample
export XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"

"$PY" -B n118_register.py --out . --workers 48 --max-per-slide 4000
"$PY" -B n118_extract.py --sample --registration registration.csv \
  --calibration calibration_rows.npy --out sample --workers 48
"$PY" -B n118_qc.py --labels sample/labels.npz --out sample
```

For a future full run, point extraction to a fresh output directory under this directory and substitute `--all` for `--sample`. It will emit all 412,941 rows using the same fixed calibration cohort. To extract an arbitrary set, substitute `--rows /path/to/rows.npy`, a one-dimensional array of unique integer global row IDs. The script sorts the requested rows and processes any additional calibration rows internally. Only requested rows are exported in `labels.npz`. The output directory is locked during extraction. Repeat the same extraction command to reuse completed shards. The manifest binds the cache to input file identity, row IDs, calibration, registration, code and chunk size. Workers mmap both image arrays, and the parent publishes each compressed shard with an atomic rename. Interrupted or unreadable shards can be recomputed.

```bash
"$PY" -B n118_extract.py --all --registration registration.csv \
  --calibration calibration_rows.npy --out full --workers 48
"$PY" -B n118_qc.py --labels full/labels.npz --out full
```

## Implementation

- Registration starts with 4,000 randomly sampled clean split-0 rows per slide. For each channel it uses up to 384 bright cells, preferring the released antibody-positive gate when the gate is reliably brighter in that channel. It uses the bright channel tail when a gate is unavailable, has fewer than 32 examples, or its median is at or below the unselected 90th percentile. The estimator averages normalized correlations of background-subtracted, tapered central crops. Positive `dy, dx` move the phase aperture down and right into fluorescence coordinates. The CSV reports integer peaks used in extraction, interpolated peaks, and 95% percentile intervals from 1,000 whole-FOV resamples. Intervals describe sampling uncertainty within the selected cohorts. Fluorescence uses native index `5 - channel` throughout. [Registration and bootstrap](n118_register.py#L67) · [Native channel convention](../../../../bsccm/dense_aux.py#L28)
- The extraction uses the connected central phase component after smoothing, hole filling, and a 3-pixel Euclidean dilation. The annulus uses distances of 7 through 15 pixels from the undilated object within the central 101 × 101 window and excludes other phase components with a 3-pixel margin. Shifts move integer coordinates without rotating, interpolating or wrapping pixels. The foreground sum is corrected by local median times area and by the released position-dependent shading gain. Each checkerboard half uses its own annulus median and scales to full aperture area. The reversed control changes only the offset sign. [Geometry and measurement](n118_extract.py#L29) · [Shading gain](n118_extract.py#L292)
- Spectra are estimated separately by draw from the mean difference between the released positive examples and unselected cells on the same slide. The two-component model uses the single antibody and autofluorescence. The all-antibody model uses four pooled spectra. The solver uses the authors' fixed-spectrum nonnegative weighted L1 objective with the local annulus supplying background. Both offset arms and both halves share spectra, calibration and normalization fitted to the registered full aperture on clean split 0. [Solver and spectra](n118_extract.py#L97) · [Authors' demixing code](https://github.com/Waller-Lab/BSCCM/blob/main/bsccm/fluorescence_processing/do_demixing.ipynb)
- Normalization uses v10's numeric single-marker cofactors, the v3 unstained median/MAD for pooled marks and q10 for autofluorescence, and v5's per-slide robust scaling and masks. The registered values are integrated counts. This applies the same numerical cofactors to the new aperture's units, whose scale differs from the authors' crop-average fluorescence columns. The v4 position detrend is excluded so the FOV test measures the aperture pipeline itself. For the batch-0 CD123/HLA-DR/CD14 group and both CD16 groups the unstained dispersion reached the v3 MAD floor of `1e-6`. This makes those exploratory targets particularly sensitive to clipping. [Normalization code](n118_extract.py#L176) · [v3](../../../../scripts/make_targets_v3.py#L23) · [v4](../../../../scripts/make_targets_v4.py#L1) · [v5](../../../../scripts/make_targets_v5.py#L15) · [N051 decision](../../../notebook/KNOWLEDGE.md#L7)
- QC reuses the N113 all-19 member recipe and validates every saved global row sequence. It scores paired, unmasked rows, retaining a full-v10 Pearson column to expose any difference in coverage. FOV share is the cell-weighted between-FOV sum of squares divided by total cell sum of squares. Draw-level pooled scores include between-slide variation, and the CSV also contains per-slide results. Split-half reliability is Pearson plus the Spearman–Brown estimate. Lymphocytes use the exact N113 three-head proxy. Separation compares released positive examples against unselected cells for single stains. For pooled stains the comparison is relative to v10, using its clean split-0 p90 and p50 thresholds. Unselected cells can contain marker-positive cells and the pooled contrasts are tied to the reference labels. [QC scoring](n118_qc.py#L113) · [N113 member recipe](../../N113-review-common-11-goal-after-6-flat-attem/n113_diag.py#L18) · [N113 lymphocyte proxy](../../N113-review-common-11-goal-after-6-flat-attem/n113_verify_ab.py#L12)

## Sample results

Registration estimated 132 slide/channel translations across 22 slides. Each slide had 4,000 eligible sampled rows, of which 422–984 distinct crops contributed to registration. There were 57 gate-based channel estimates and 75 bright-channel-tail estimates. All intervals used at least 47 fields. No peaks hit the ±12-pixel search boundary and no interval spanned more than 4 pixels along either axis. Integer horizontal shifts were −1 to +6 pixels and vertical shifts were −2 to +1 pixels. Median shifts in channel order were `(0,1), (0,1), (0,2), (0,4), (-1,2), (-1,4.5)` pixels. [Registration CSV](registration.csv)

The extraction processed 88,000 calibration and 18,920 requested GOAL rows. Of those GOAL rows, 18,907 had usable phase masks and 13 failed the phase-core check. Slide median apertures ranged from 3,049 to 3,780 pixels, about 24–29% of the inscribed 128-pixel circle. Bright-cell radial profiles and ten example overlays showed cell signal extending well beyond the preregistration's rough 20–30 pixel diameter in these native crops. Masks were spot-checked, and touching cells can still be joined into one phase object. The small displacement relative to the aperture limits the strength of the sign-reversed control. [Coverage CSV](sample/qc_coverage.csv)

In the table, triples are **v10 / registered / sign-reversed**. Split-half Pearson is for registered / sign-reversed. AUROC is within predicted lymphocytes.

| Draw | Marker | Paired n | Ensemble Pearson | Between-FOV share | Split-half | Separation AUROC |
| --- | --- | ---: | --- | --- | --- | --- |
| 0 | CD19 | 1,299 | .390/.524/.488 | .608/.251/.263 | .901/.904 | .724/.760/.754 |
| 0 | CD56 | 1,500 | .488/.378/.305 | .422/.214/.225 | .925/.859 | .984/.980/.984 |
| 0 | HLA-DR | 2,271 | .527/.661/.662 | .185/.192/.192 | .989/.990 | 1.000/1.000/1.000 |
| 0 | CD3 | 629 | .822/.716/.721 | .255/.277/.252 | .882/.895 | .991/.992/.991 |
| 1 | CD19 | 722 | .409/.299/.282 | .473/.199/.190 | .943/.960 | .633/.536/.527 |
| 1 | CD56 | 2,107 | .576/.631/.656 | .361/.168/.173 | .985/.988 | .970/.970/.967 |
| 1 | HLA-DR | 3,416 | .448/.454/.451 | .256/.123/.123 | .986/.985 | 1.000/.954/.953 |
| 1 | CD3 | 2,968 | .769/.810/.813 | .150/.136/.138 | .992/.994 | .994/.996/.997 |

Pooled Pearson for CD3/CD19/CD56, CD45, and CD16 respectively was `.814/.757/.754, .778/.614/.607, .872/.831/.762` in draw 0 and `.795/.805/.782, .661/.393/.383, .786/.404/.436` in draw 1. Pooled CD123/HLA-DR/CD14 was `−.289/−.308/−.302` in draw 0 and masked by v10 in draw 1. The autofluorescence subset was `.153/.661/.622` and `.534/.722/.710` in draws 0 and 1. These secondary results do not enter the decision. [Metrics CSV](sample/qc_metrics.csv) · [Reliability CSV](sample/qc_reliability.csv) · [Separation CSV](sample/qc_separation.csv)

## Files and verification

- `n118_register.py`, `n118_extract.py`, `n118_qc.py` and this README are in the assigned folder. The three scripts are the integration units. The scripts need the frozen historical N113 and N085 artifacts for QC. No existing live-tree file needs editing for the standalone CLI.
- `registration.csv` and `calibration_rows.npy` hold the shifts and exact clean calibration row IDs. `sample/chunks/` holds the manifest; the 418 pixel shards (40 MB, cache only) were deleted after QC (Claude, 2026-12-08, inode quota) and are recomputed by the extraction command. `sample/labels.npz` holds global IDs, names, mask, geometry, batch/FOV/slide/split metadata, and `Y[row, arm, aperture_sample, target]`. Arms are registered then reversed. Aperture samples are full, even, odd. Masked slots have zero labels. Geometry columns are status, aperture area, annulus area. Status codes 0 through 4 are valid, nonfinite phase, failed core or tiny object, insufficient annulus, and insufficient checkerboard pixels.
- `sample/spectra.csv`, `sample/normalization.csv`, and the five `sample/qc_*.csv` files hold the fit and QC reports. The sample output occupies about 16 MB by file size.
- Synthetic checks passed for all six channel signs, neighbor exclusion, constant background, the reversed-offset control, 75 comparisons to a constrained reference solver, field shares, and separation. A repeated extraction reused all 418 chunks and produced a byte-identical label NPZ. All 22 published N113 target/draw counts and v10 Pearson scores reproduced to a maximum absolute error of `3e-15`. The sample used CPU only. Full-pack wall time and complete mask geometry were not tested. No model was trained, no SLURM job was submitted, and no existing repository file was changed.
