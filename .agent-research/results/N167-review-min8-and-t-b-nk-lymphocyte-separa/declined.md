# Declined and Refuted Directions (`N167` review; checked against `KNOWLEDGE.md`, `GOAL.md`, `N158/declined.md`)

1. **Virtual staining / image synthesis:** Explicitly excluded by user ("virtual staining is not the scope that you should do with this, this is just about to find the best possible alignment for label-free images with the markers").
2. **Transductive / test-draw leakage:** Test-draw images, labels, normalization statistics, threshold fitting, or test-draw Z-scoring must NEVER enter training, SSL pretraining, calibration, or ensembling (`declined.md` / `N152` Red-Team fix). Test-slide background calibration (`K048`) is an open user ruling: disclose, do not extend.
3. **Hand-coded lineage-exclusivity biological priors on BSCCM:** Explicitly forbidden (`K005`/`A5`). Only learned cross-cohort priors from external jointly measured datasets are allowed.
4. **Refuted model/loss/data directions (do not repeat):**
   - **DANN** (`K018`), **DSU / Rank-N-Contrast / isolated single-draw specialists** (`K053`), **Shared 32-d masked AE bottleneck** (`K057`, `N131`), **Per-slide source decomposition `--decomp-sources` on BSCCM** (`K058`, `N128` Stage-2).
   - **`FOVBatchSampler` (`--fov-batch`)** (`K062`, `K064`, `K081`): starves rare `CD123+` batch diversity (`-0.087` to `-0.216`).
   - **Naive shared-row S-BIAD452 transfer (`K046`, `N081`)** without per-dataset affine/FiLM adapters.
   - **Non-SSL channel dropout (`--led-drop 0.2`) on ViT backbones** (`K075`, `N150`) and **bilinear `352px` RoPE ViT fine-tuning** (`K080`, `N154`).
   - **`dual_zoom=2` (`64px` input crop) + `HierLymphHead` + `CD56` `ONLY_WF` reclaim** (`N160`): drops `min8` to `0.4160`, `mean8 -0.0180 p=0.0000`, `macro_prauc 0.6332`.
   - **Lowering `lin_pos_w_cap` from `35.0` to `2.0` on ConvNeXt (`N162`, `N164`)**: hurts `min8`, `bal_raw`, and `NK` recall (`-4.48 pp p=0.039` vs `N159`).
   - **Lymphocyte contrastive weighting (`0.25/0.20`) on `304M SuperBloom-L` (`N166`)**: drops `min8` to `0.3584` and `bal_raw` to `0.6493 < 0.6549`.
   - **Dryad `10.5061/dryad.ht76hdrk7` (`exp1.zip`)** (EBV LCL + 395 primary singlets only, `K078`) and **`S-BIAD505` Panel C** (truncated `.czi`, `K078`).
   - **Aharoni et al. 2025 (`DOI 10.1117/1.JBO.30.1.016007`):** Email-only request-walled dataset; user declined pursuing it ("make due without the dataset"). Rely strictly on our 6 already-downloaded open corpora (`BSCCM`, `S-BIAD452`, `Cleanet A8`, `LymphoMNIST`, `BBBC045`, `Guck RT-DC`).
