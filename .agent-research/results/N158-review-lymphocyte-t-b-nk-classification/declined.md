# Declined and Refuted Directions (checked against KNOWLEDGE.md, GOAL.md, and user rulings)

1. **Virtual staining / image synthesis:** Explicitly excluded by user ("virtual staining is not the scope that you should do with this, this is just about to find the best possible alignment for label-free images with the markers").
2. **Transductive / test-draw leakage:** Test-draw images, labels, normalization statistics, threshold fitting, or test-draw Z-scoring must NEVER enter training, SSL pretraining, calibration, or ensembling (user standing rule + N152 Red-Team fix). Test-slide background calibration (`K048`) is an open user ruling: disclose, do not extend.
3. **Hand-coded lineage-exclusivity biological priors on BSCCM:** Explicitly forbidden by user ruling (K005/A5). Only learned cross-cohort priors from external jointly measured datasets are allowed.
4. **Refuted model/loss/data directions (do not repeat):**
   - **DANN** (`K018`) and **DSU / Rank-N-Contrast / isolated single-draw specialists** (`K053`): flat/harmful.
   - **Shared 32-d masked marker AE bottleneck** (`K057`, N131): drops `mean8` to `0.526` and `CD19` to `0.07`.
   - **Per-slide source decomposition (`--decomp-sources`) on BSCCM** (`K058`, N128 Stage-2): slide-markers are confounded, drops `b01 CD19` `0.455 -> 0.017`.
   - **`FOVBatchSampler` (`--fov-batch`)** (`K062`, `K064`, `K081`): starves rare `CD123+` batch diversity and collapses `CD123` (`-0.087` to `-0.216`) even when restricted to `CD19`/`CD56` targets.
   - **Naive shared-row S-BIAD452 transfer (`K046`, N081)** without per-dataset affine/FiLM adapters.
   - **Non-SSL channel dropout (`--led-drop 0.2`) on ViT backbones** (`K075`, N150): collapses `CD123` (`-0.086` to `-0.179`).
   - **Short-schedule bilinear `352px` RoPE ViT fine-tuning** (`K080`, N154): `min8 -0.0629`, `CD123 -0.1350` vs `224px`.
   - **Dryad `10.5061/dryad.ht76hdrk7` (`exp1.zip`):** Contains EBV-transformed lymphoblastoid B cell lines + only 395 annotated primary B/T singlets (`K078`); declined for B/T training.
   - **`S-BIAD505` Panel C (`CD19`):** Upstream `.czi` truncated past `4.15 GB` before scene 250 (`K078`); intact scenes `0..71` are Panel A (`CD45/CD3/CD4`) only.
