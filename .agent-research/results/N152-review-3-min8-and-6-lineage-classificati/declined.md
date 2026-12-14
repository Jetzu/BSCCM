# Declined and Refuted Directions (Do Not Repeat)

## User Rulings (Hard Constraints)
- **NO virtual staining:** User explicitly scoped out virtual fluorescence/Wright staining tasks (2026-12-14); stay focused on label-free (LF) image -> surface marker alignment and 6-lineage classification.
- **Strictly inductive protocol:** Held-out blood-draw images and labels (`b1to0` test draw 0; `b0to1` test draw 1) and held-out external donors (`sample2` S-BIAD452; `HD BM 2` Cleanet A8; `CRF130,CRF132` BBBC045; `split==1` Guck RT-DC) must NEVER be used in training or SSL pretraining.
- **No fluorescence inputs & clean labels only:** Zero fluorescence channels may enter LF models; truth is position-detrended `targets_v5cx_v10.npz` (no label cleaning to match model errors).
- **No hand-coded lineage-exclusivity rules or diagnosis metrics** (2026-11-17): learned priors from external jointly measured data (Cleanet/S-BIAD452) are allowed, hard-coded biological rules are forbidden.
- **Test-slide background calibration (`K048`)** is disclosed as an open user caveat — do not extend.
- **Ignore `NO USP` warning** from `state.sh` (standing user ruling).

## Refuted Directions from `KNOWLEDGE.md` (Memory / Prior Reviews)
- **Narrow 32-d masked-AE shared latent (`K057` / `N131` KILL):** Collapses markers (`min8 0.073`, `CD19 0.07`, `HLA-DR -0.05/-0.12`).
- **Per-slide source-decomposed BSCCM heads (`K058` / `N128` Stage 2 KILL):** Each BSCCM target occupies one slide per draw, so slide deltas absorb the marker (`b01 CD19 0.455 -> 0.017`).
- **Blind `--led-drop 0.2 --fft-mix 0.5 --slide-coral 0.02` on non-SSL 24-ch `LFBackbone`s (`K075` / `N150`):** Without 24 SSL missing-channel presence planes, zeroing LED channels collapses `CD123` by `-0.09` to `-0.18`.
- **Single-draw adversarial domain invariance (`DANN`, `K018`), test-time `AdaBN` (`K023`), `DSU` (`N115`), `Rank-N-Contrast` (`N119`), `HL-Gauss` (`K042`), `Dual-Zoom` trade-off (`N144`), strict OOF distillation (`N143`):** All flat or worse on `min8` / cross-draw generalization.
- **Adding more external lineage-only data blindly (`N146` `BBBC045 + Guck`):** Dilutes BSCCM `CD19`/`CD123` (`min8 0.3748`) and ImageStream 15-donor gain was `< 0.004`.
- **Cluster notes (`memory/jureca-setup.md`):** JURECA-DC `dc-hwai` nodes have 4x H100 (94 GB), max 64 cores (`4x16`), no internet on compute nodes, download on login nodes only; `OPENBLAS_NUM_THREADS=8` required on login nodes.
