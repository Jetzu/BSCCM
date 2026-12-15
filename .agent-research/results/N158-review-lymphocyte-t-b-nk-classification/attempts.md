# Stalled Attempts Since N125 / Since Review N152

Baseline before stall counter: `GOAL.md best = 0.4128` (`N144`, noise SD = `0.0175`; 2x noise threshold for `improved` = `0.4478`). Target = `0.80` `min8` over 8 single markers, paired with user priority on 6-lineage classification (especially lymphocyte `T / B / NK` separation).

- `N153` | `module` | `flat` (`0.4353` CrossFam-Clean50 vs `0.4478` bar) | Stage-2 BSCCM polish of Multi-Corpus SuperBloom-L + strictly inductive cross-family calibration (`CD123 +0.0710 p=0.997` over Stage-1; `CrossFam-CleanFull+Prior` sets `mean8 0.6842`, `GOAL 0.7103`, `HLA-DR 0.5056`, `macro_prauc 0.6970`).
- `N154` | `paradigm` | `worse` (`0.3520` vs `0.4128` best, `-0.0629 p=0.0025` vs `224px` SBL) | High-resolution `352px` (`22x22` RoPE) SuperBloom-L at `bs=64` for 6 epochs (`CD123 -0.1350`, `slide_ctrl` improved `0.0390 -> 0.0323`).
- `N155` | `paradigm` | `flat` / `KILL` (`0.3807`, `CD123 -0.2163 CI [-0.3369, -0.0912] p=0.0000`) | Target-selective within-FOV GAR (`CD19`/`CD56` only) + Cleanet HLA-DR prior with `--fov-batch 8` (isolated `FOVBatchSampler` as cause of `CD123` collapse).
- `N156` | `paradigm` | `flat` (`0.4406` N148+SBL+N156 ensemble / `0.4245` standalone vs `0.4478` bar) | Lymphocyte-focused multi-corpus training (`BSCCM + LymphoMNIST 64k BF T/B + S-BIAD452 + Cleanet A8` regression) — sets `S-BIAD452 r_mean_9 0.7227` (`CD19 +0.0715` to `0.4896`, `NK 86.1%`), `LymphoMNIST 95.28%`, `Cleanet 0.4501`.
- `N157` | `module` | `flat` (`0.4400` standalone 2-seed high vs `0.4478` bar) | Stage-2 BSCCM equivariant polish of `N156` (`min8 0.4400`, `HLA-DR +0.0093 p=0.989` vs ConvNeXt-B, `bal_raw 0.6624`, `macro_prauc 0.6912`, `T 78.6% / B 40.8% / NK 62.9%`).

All 5 attempts assumed global FOV-offset-contaminated single-stain training gates, myeloid-dominated unweighted negative sampling in within-slide AUROC, unnormalized binary logit scales, and autofluorescence-coupled NK scoring on full-FOV `128px` BSCCM crops.
