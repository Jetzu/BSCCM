# N101 step 1 · Can frozen LF features predict same-cell Wright morphology?

**The Wright measurements and blinded montage are available. The continue/kill decision is pending the full frozen-feature extraction.** Neither seed-0 N051 feature dump contains a Wright-paired cell. The analysis uses only Wright measurements, row identities, field groups and frozen LF inputs. No job was submitted.

## Paired cohort

The crops are in `/hnvme/workspace/v181bb10-bsccm/pack/histology.npy`, a memory-mapped uint16 RGB array of shape (15712, 398, 398, 3). Crop `r` belongs to global LF row `pack/hist_cells.npy[r]`. The inverse mapping agrees exactly with `targets_v5cx_v10.npz["hist_row"]` and exhausts its nonnegative rows. The descriptor CSV contains one row per pair in histology order. Join on global row `G` and verify `hist_row` before analysis. [Mapping check](n101_common.py#L16) · [Per-cell measurements](n101_descriptors.csv)

| Draw | Paired cells | Slide | Distinct FOVs | Single-cell FOVs | Existing pair-suspect flag |
|---|---:|---:|---:|---:|---:|
| 0 | 10,015 | 2 | 2,774 | 461 | 219 |
| 1 | 5,697 | 19 | 1,962 | 515 | 348 |

All eligible pairs enter extraction, including those carrying the pre-existing pair-suspect flag. The flag is retained for audit and plays no role in segmentation, folds, shuffling or fitting.

## Measurements and blinded inspection

The montage shows 16 randomly selected crops, eight per draw, sampled before segmentation QC and presented in shuffled order. Within each panel, the left image is border-white-balanced RGB. The right image adds a green cell contour and a gold nuclear contour. Only the slot number is visible. Keep the montage key separate during review. Slots 08 and 13 illustrate how a faint cytoplasmic extension can fall outside the cell contour. Slot 12 illustrates the ambiguity of the nuclear boundary in a granular cell. These are stain-derived proxies. Their agreement with manual nuclear annotations has not been measured. [Blinded montage](n101_blinded.png) · [Slot key](n101_montage_key.csv)

The measurement grid is a 2 × 2 block mean at 0.1068 µm per pixel, using the repository's native Wright calibration of 0.0534 µm. Optical density (OD) is the negative log of per-channel intensity relative to the median of a ten-pixel outer border. A threshold on smoothed mean OD selects cell pixels. Its floor, border-noise term and Otsu term allow the boundary to follow weakly stained cytoplasm. After closing, the connected component with greatest overlap with the central disk supplies the cell mask. Small, off-centre and crop-edge failures are recorded. All thresholds use the individual image. [Segmentation implementation](n101_wright.py#L22) · [Repository pixel calibration](../../../../scripts/audit_match.py#L17)

| Column | Measurement |
|---|---|
| `nucleus_area_um2` | Threshold the smoothed minimum of red and green OD within the cell. Open the mask, remove small components, retain separate lobes and fill holes. Multiply total nuclear pixels by grid pixel area. |
| `nucleus_cell_ratio` | Nuclear area divided by filled cell area. |
| `nuclear_solidity` | Nuclear area divided by the raster convex-hull area of the union of nuclear components. Low values reflect concavity or separated lobes. |
| `cyto_texture_energy` | Mean squared high-pass response in OD². Subtract a one-grid-pixel Gaussian blur from mean OD. Its kernel has a three-pixel radius. Erode the cytoplasmic mask by the full 7 × 7 footprint so nuclear and background edges cannot enter the response. Require at least 30 interior pixels. |

Missing measurements are blank. The CSV retains the masks' pixel counts and the QC reason. A small cytoplasmic interior invalidates only texture. Where the nucleus cannot be segmented, all four descriptors are undefined. Local blur, illumination and stain variation can influence these proxies, particularly texture and solidity.

### Full-cohort yield

| Descriptor | Finite in draw 0 | Finite in draw 1 | Pooled median | Pooled 25th–75th percentile |
|---|---:|---:|---:|---:|
| Nuclear area (µm²) | 9,986 | 5,646 | 29.84 | 21.52–36.79 |
| Nuclear/cell area ratio | 9,986 | 5,646 | 0.521 | 0.477–0.562 |
| Nuclear solidity | 9,986 | 5,646 | 0.971 | 0.952–0.978 |
| Cytoplasm texture energy (OD²) | 9,702 | 5,503 | 0.000065 | 0.000034–0.000116 |

Of 15,712 paired cells, 15,632 yielded all three nuclear measures and 15,205 yielded all four descriptors. Across draws, 62 cells touched the crop boundary, 12 lacked a central component, five had a small cell mask and one had no qualifying nuclear component. Another 427 had too little interior cytoplasm for texture. Solidity is concentrated near one and several outlines in the montage are close to convex. A probe that predicts these values establishes predictability of this particular threshold-derived shape measure. [Measured rows and QC codes](n101_descriptors.csv) · [Blinded contours](n101_blinded.png)

## Frozen LF features

I checked the `G` arrays in both `runs/n051_v10_base_{b01,b10}/features.npz` dumps against the v10 row map. The b01 dump contains 154,268 rows and b10 contains 282,396. Neither has a row with `hist_row >= 0`. The normal dump enumerates the original training/evaluation rows and both original N051 runs excluded GS. Older histology feature caches use different encoders. [Training-row filter](../../../../scripts/train_lf.py#L102) · [Original dump loop](../../../../scripts/train_lf.py#L654)

To keep the encoder inductive, each draw uses the seed-0 checkpoint whose SSL and supervised training excluded that draw. Draw 0 uses b10, draw 1 uses b01. The extractor checks the checkpoint configuration, final epoch and actual supervised training row IDs. It uses the repository's raw LF loader and flat-field normalization, all 23 LED channels and phase, plus the 24 presence maps expected by the SSL-initialized ResNet-50. The encoder runs in evaluation/inference mode with fixed BatchNorm statistics. Each NPZ contains `G`, `hist_row`, `batch`, `encoder` and a 2,048-dimensional pooled vector `H` stored in fp16. [Checkpoint and forward pass](n101_extract.py#L17)

## Ridge analysis and gate

Each draw gets its own ridge fits because its frozen encoder has a different feature basis. Five deterministic GroupKFold folds hold entire (slide, FOV) groups out of probe fitting. Fields and fold assignments are fixed before dropping descriptor-specific missing values. Scalers and intercepts use only each training fold. The ridge penalty is fixed in advance at 0.1 for mean squared error on standardized features (equivalent sklearn alpha = 0.1 × training count). [Grouped fits](n101_probe.py#L76) · [Ridge solver](n101_probe.py#L53)

For each descriptor, compare the true alignment with 20 uniform random permutations within the same field among its eligible cells. Each shuffle re-pairs training and test rows and refits ridge on the shuffled training pairs. The seed is 101 plus the cell draw. The code permutes the target rows, which is equivalent to the inverse permutation of LF feature rows. Uniform permutations can leave some pairs intact, and singleton fields always keep their pair. Each score row includes the actual fraction left intact. [Permutation](n101_probe.py#L41) · [Independent shuffled-feature control](n101_check.py)

The reported true Pearson r is the arithmetic mean of the ten held-out fold correlations, weighting each draw equally. The shuffle baseline averages the same ten folds over the 20 shuffles. Continue only if true r minus mean shuffled r is at least 0.10 on at least two of the four descriptors. A completed analysis writes `n101_folds.csv` (cell-to-fold map), `n101_fold_scores.csv` (all 840 correlations and denominators), `n101_gate.csv` (four descriptor results), and `n101_decision.json`. The inputs must cover the full GS cohort and agree on both global and histology IDs. [Join checks](n101_probe.py#L22) · [Decision calculation](n101_probe.py#L117)

## Reproduction and integration

Run from this directory. The descriptor CSV and montage are already built. For the remaining work, the single-GPU script reserves 30 minutes (0.5 GPU-h), with 16 host CPUs for parallel LF reads. The convolutional encoder is the GPU stage. The ridge solves and segmentation use CPU parallelism. A GPU-to-48-core timing ratio was not measured here.

```bash
work=/hnvme/workspace/v181bb10-bsccm
py=(apptainer exec -B /hnvme,/home/hpc "$work/env/bsccm.sif" python3 -IB)

# Optional rebuild on a 48-core CPU allocation
"${py[@]}" n101_wright.py --workers 48 --out "$PWD"

# User submission. Run the following CPU analysis after successful extraction.
sbatch n101_extract.sbatch
"${py[@]}" n101_probe.py --features "$work/runs/n101_gs_features" --out "$PWD" --threads 48

# Reproduce segmentation, grouped-ridge and encoder controls on CPU
"${py[@]}" n101_check.py --encoders
```

The extraction job stores its two large feature arrays under the work volume. Set `N101_FEATURE_DIR` before submission to override their directory and pass the same path to the probe. A partial extraction produced with `--limit-per-draw` belongs in scratch and fails the full-cohort input check. For interrupted segmentation, `--scratch DIR` caches completed 512-row blocks keyed by measurement script and crop file timestamp.

The package runs in place and requires no live code edits. The integration agent can record the completed result against the existing N101 item, using the descriptor/QC artifacts here and the gate outputs once available. Step 2 has its own registration. No training or notebook commit is part of this writer handoff.

## Executed controls and limits

The sandbox could not FUSE-mount the SIF. I used Apptainer with the unpacked project image at `/tmp/n093_codex/image`, isolated Python (`-IB`) and scratch under `/tmp/n101_codex`. The following checks ran on CPU.

- Four real GS cells per draw went through the production extraction entry point with both actual checkpoints. Each output was finite and had shape (4, 2048). On four additional cached non-GS rows per encoder, the lowest cosine similarity between this CPU fp32 forward and the repository's cached GPU bf16 features was 0.999991. [Encoder comparison](n101_check.py)
- Synthetic Wright controls exercised an empty crop, two separated lobes of known pixel area, and both flat and textured cytoplasm. Sixty independently standardized sklearn ridge fits with explicitly shuffled LF rows reproduced the optimized correlations within absolute tolerance 1e-11. A pure field-level signal gave delta zero within that tolerance. [Executable controls](n101_check.py)
- A synthetic two-draw run through the probe entry point exercised permuted input-file order, real FOV keys, missing texture values, 2,048 feature columns, five disjoint folds per draw and all 840 score rows. Synthetic test results were kept in scratch and contribute no biological evidence.
- The sbatch passed shell syntax validation. An attempted probe on the eight-row smoke dump correctly rejected incomplete coverage before writing a decision. Full GS inference on CUDA, its cluster runtime and real-data CV correlations remain untested. No conclusion about the preregistered gate follows from the CPU smoke tests.
