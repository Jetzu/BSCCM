# N167 Bottleneck Diagnosis (`D1`–`D3` Verified Source-Draw Diagnostics)

**Primary Gap:** `N159`–`N166` lifted FOV-clean 6-lineage classification (`bal 68.7%`, `clean_bal 72.5%`, `NK 75.0%` clean, `PR-AUC 0.768`), yet BSCCM worst-marker Pearson `r` (`min8`, `CD19`) stalled at `0.4325–0.4444` (vs `0.80` target; bar `0.4478`) and `pair_T_NK` stalled at `0.8718–0.8815` (`< 0.885`).

**Verified Bottleneck Hypotheses & Quantitative Evidence (`BSCCM_n167_d1_fov_var.csv`, `BSCCM_n167_d2_d3_diag.json`):**

1. **Continuous `v10` MSE targets lack training-only FOV random effects (`--fov-re`), fitting FOV background pedestals instead of cell morphology:**
   - Across source-draw cells in `targets_v5cx_v10.npz`, the within-FOV median of globally negative (`<= GMM thr`) cells explains **`44.18%` (Draw 0) and `31.29%` (Draw 1)** of total `single:CD19` variance (`76.81%` / `63.10%` of negative-tail variance) and **`27.07%` / `25.00%`** of `single:CD56` variance (`HLA-DR`: `3.68%` / `13.41%`).
   - All `N159`–`N166` runs set `--fov-re 0`, forcing the shared trunk `h` to regress FOV-level background spikes. Enabling `--fov-re 0.05` (`TrainAdapters`) with i.i.d. sampling (no `--fov-batch`, avoiding `K062` `CD123` collapse) absorbs source-FOV intercepts while setting `readout = 0` at inference.
   - *Falsifier:* `--fov-re 0.05` fails if `CD19`/`CD56` `min8` or `HLA-DR` fails to exceed `N159` (`0.4426` / `0.4835`).

2. **`ONLY_GLOB` masking hides hard neutrophil mimics on `CD19`, while `S-BIAD452` `CD3+CD56+` NKT cells directly contradict `T vs NK` (`CD56`) and `Guck RT-DC` (`431` NK) was omitted:**
   - Masking `ONLY_GLOB` (`pg & ~pw`) rather than relabeling it as `y_B = 0` drops the exact `128` (Draw 0) / `17` (Draw 1) bright-FOV neutrophil spikes, leaving `B -> Neutro` at `18.97%` globally in `N159` and `N159+N165`.
   - In `S-BIAD452` (`274,050` cells), **`4,178 / 11,620` (`35.96%`) of `CD56+` cells are `CD3+CD56+` NKT cells** — supervised as `T` (`0`) in `_ifc_5lin_matrix` while supervising high `single:CD56` via `IFC_SHARED`, fighting `T` vs `NK` separation! Meanwhile, `guck_3zkvw_pack` (`16,841` `split0` cells across 6 lineages incl. `431` `NK`, `199` `Baso/pDC`, `1,002` `B`, `2,883` `T`) was excluded from `N159`–`N166`.
   - *Falsifier:* Relabeling `CD19` `ONLY_GLOB -> 0`, masking NKT cells from S-BIAD452 5-lin/CD56, and adding `guck` fails if `global B -> Neutro` stays `>= 15%` or `pair_T_NK` fails to exceed `N159` (`0.8718`).

3. **Raw 24-ch inputs retain `59.1%` slide-identifying background drift in the cell-free outer annulus, while `ConvNeXt` `GAP` dilutes central lymphocyte chromatin:**
   - On `778` Draw-0 cells across `10` slides (chance `10.0%`), linear logistic regression on just the `23` per-image **outer-annulus (`r > 44 px`) medians predicts slide ID at `59.1%`** (vs `40.5%` on inner `r <= 36 px` pixels). Strictly per-image outer-annulus subtraction reduces core slide predictability immediately (`40.5% -> 32.9%`, `-7.6 pp`) with zero test-draw/batch/slide leakage (`K048`-clean).
   - Adding a zero-initialized residual `CenterROIFusion` on the central `50%` spatial feature map sharpens nuclear/granule cues without dropping surrounding context (avoiding `N160`'s `64px` input collapse).
   - *Falsifier:* `--annulus-sub 1.0 --center-roi 1` fails if `slide_ctrl` stays `>= 0.030` or `min8` / `CD123` degrades vs `N168`.

4. **`~90%` unobserved BSCCM source-draw entries leave `304M ViT-Large` (`N161`/`N163`) knowledge un-distilled into single-model `ConvNeXt`:**
   - Distilling frozen orthogonal ViT-Large teachers (`N161 SuperBloom-L` + `N163 DinoBloom-L`) strictly on **unobserved source-draw cells (`PM`) restricted to the 6 clean markers (`HLA-DR, CD123, CD45, CD3, CD14, CD16`)** injects cross-family inductive bias without contaminating `CD19`/`CD56` with noisy ViT regression.
   - *Falsifier:* `--pseudo` student fails if `mean8`/`HLA-DR`/`CD123` stays flat vs `N168` (`--fov-re`).
