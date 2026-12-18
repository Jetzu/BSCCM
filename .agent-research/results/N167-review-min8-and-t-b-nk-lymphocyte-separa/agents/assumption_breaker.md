# Assumption Breaker Report (`N167` Review)

## 1. Broken Hidden Assumptions (`N159`–`N166`)

1. **`ONLY_GLOB` masking hides the hardest `CD19` artifact mimics (`bsccm/lineage.py:97-102`).**
   `compute_bsccm_lineage_gates` masks (`m_bin=False`) `ONLY_GLOB` cells (`pg & ~pw`, globally positive but negative after FOV-median subtraction). Auditing `targets_v5cx_v10.npz` shows `CD19` has `128` `ONLY_GLOB` false positives vs `327` `n_pos` in `b0to1` (`28.1%` of global `CD19+`), and `17` vs `100` in `b1to0` (`14.5%`), plus `489`/`136` `ONLY_WF` (`~pg & pw`) cells. Masking `ONLY_GLOB` hides bright-FOV mimics from focal BCE, pairwise AUROC, and `within_slide_lymph_contrast`, leaving `n159_s2_cnxb_ens2` at `18.97%` global `B -> Neutro` confusion (vs `3.85%` `clean_fov`). `N160` bundled `CD56` reclaim with `dual_zoom=2` + `HierLymphHead`, so `CD19` `ONLY_GLOB -> 0` hard-negative relabeling remains untested.

2. **Continuous `v10` MSE targets have `--fov-re 0` (`scripts/train_lf.py`, `bsccm/heads.py:136-176`).**
   All `N159`–`N166` runs trained `model['reg']` on uncorrected `targets_v5cx_v10.npz` with `--fov-re 0`. Per-FOV negative-median baseline accounts for **`44.18%` (`draw=0`) / `31.29%` (`draw=1`)** of total `single:CD19` variance (`76.81%` / `63.10%` of negative variance) and **`27.07%` / `25.00%`** of `single:CD56` variance. Nearly half of `CD19`'s MSE gradient fits unlearnable FOV baseline spikes.

3. **`S-BIAD452` `CD3+CD56+` NKT contradicts BSCCM `CD56`, while `guck` is omitted (`bsccm/lineage.py:130-137`, `bsccm/ext_lineage.py:25-30`, `scripts/train_lf.py:783,1058-1061`).**
   In `sbiad452_pack`, **`4,137 / 11,620` (`35.60%`) of `CD56+` cells are `CD3+CD56+` NKT** (vs `6,155` pure `NK`). `compute_ifc_lineage_labels` labels these NKT cells as `T` (`0`), yet `IFC_SHARED` simultaneously regresses `model['reg']`'s `single:CD56` via `ifc_affine` on the same NKT cells—forcing `h` to encode `CD3+` NKT as `CD56`-high while `lin`/`lymph_supcon` pulls them away from `NK` (`CD56`). Meanwhile, `N159`–`N166` ran `--ext-lin-packs lymphomnist,bbbc045`, omitting `guck_3zkvw_pack` (`split0` = `431` `NK`, `199` `Baso/pDC`, `2,883` `T`, `1,002` `B`, `3,641` `Mono`, `7,904` `Neutro` across 100 RT-DC sessions).

4. **Static slide subtraction + uniform `GAP` / accidental `SuperBloom-L` `avg` pool dilute central chromatin (`bsccm/gpu_norm.py:21-32`, `bsccm/encoders.py:66`).**
   `GPUNorm` subtracts only static slide-wide `backgrounds_p50.npy` (`slide_ctrl = 0.0294–0.0391`). `ConvNeXt` uses 2D `GAP` over its $4\times 4$ map (where a ~40–60 px lymphocyte is <25% of crop area), and `bsccm/encoders.py:66` creates `vit_large_patch16_dinov3` (`SuperBloom-L`) without `global_pool='token'`, so `timm/models/eva.py:3191` defaults to `'avg'` over $14\times 14$ tokens, discarding DINOv3's pretrained CLS/register tokens.

5. **~90% of BSCCM source-draw cell×marker entries go unused across `ViT <-> ConvNeXt` (`scripts/train_lf.py:451-466`).**
   Across BSCCM source draws, **`89.12%` (`draw=0`) and `90.66%` (`draw=1`)** of `single:*` entries are unobserved (`CD19`: `90.0%` / `97.1%`). `N159`–`N166` used zero `--pseudo` cross-family distillation (`r = 0.909–0.913`, `K076`), instead using uniform test-time averaging where `ViT-L` (`CD19 = 0.358–0.393`) pulls `CrossFam-Final-All` `min8` down to `0.4325` (vs `N159+N165` `0.4444`) despite `HLADR = 0.5056` and `CD123 = 0.6492`.

---

## 2. Pre-Mortem (`N167`–`N170`)

Continuing to tune contrastive weights, `pos_w_cap`, or `HierLymphHead` on the `N159`–`N166` stack will keep **`min8` stuck at `0.43–0.445`** (since `31–44%` of `CD19` MSE variance is FOV baseline noise, `ONLY_GLOB` mimics are hidden, and `90–97%` of source cells lack `CD19` labels) and **`pair_T_NK` stuck at `~0.873–0.880`** (since `S-BIAD452` NKT contradicts `CD56`, `guck` pure `NK` is excluded, and `SuperBloom-L` averages background tokens).

---

## 3. Non-Declined Proposals

### P1. `ONLY_GLOB` Hard-Negative Relabeling + Source `--fov-re` + `guck` Restoration
- **Mechanism:** (a) Add `--lin-only-glob-neg 1` in `compute_bsccm_lineage_gates` so `ONLY_GLOB` (`pg & ~pw`) on sparse markers becomes `y_bin=0, m_bin=True`. (b) Enable `--fov-re 0.1 --re-shrink 1.0` (`TrainAdapters`) without `--fov-batch` (preserving `CD123`). (c) Restore `guck` in `--ext-lin-packs lymphomnist,bbbc045,guck`.
- **Why it moves the bottleneck:** Penalizes the `128`/`17` `CD19` bright-FOV mimics, strips `31–44%` FOV baseline variance from `CD19` MSE, and adds `431` pure `NK` + `199` `Baso/pDC` cells.
- **Expected gain:** `min8`/`CD19` `+0.015–0.025` (`0.443 -> 0.458–0.468`), `B -> Neutro` `-5–10 pp`, `NK` recall `+2–4 pp`.
- **Cheapest falsifier & GPU-h:** Stage-2 ConvNeXt-B (`ONLY_GLOB->0` + `--fov-re 0.1`, 2 seeds x 2 draws = **~1.5 GPU-h**; full S1+S2 w/ `guck` = **~4 GPU-h**). Falsify if `min8 <= 0.4426` or `CD123` drops `> 0.01`.
- **Build cost:** ~25 LOC (`bsccm/lineage.py`, `scripts/train_lf.py`).

### P2. Mask `S-BIAD452` `CD3+CD56+` NKT from Shared `single:CD56` Regression
- **Mechanism:** Strictly on `ifc.tr` via frozen training thresholds, set `ifc_mask[:, j_cd56] = False` on `CD3+CD56+` NKT cells (`4,137` rows = `35.6%` of `CD56+`) so `IFC_SHARED` `CD56` supervises only pure `CD3-CD56+` NK (`6,155`) and `CD56-` cells.
- **Why it moves the bottleneck:** Eliminates the `T` (`y_cls5=0`) vs high-`CD56` gradient conflict on `35.6%` of `S-BIAD452` `CD56+` events.
- **Expected gain:** `pair_T_NK` `+0.015–0.025` (`0.873 -> 0.888–0.898`), `T <-> NK` swap `-3–5 pp`, `CD56 r` `+0.01–0.02`.
- **Cheapest falsifier & GPU-h:** ConvNeXt-B S1+S2 (2 seeds x 2 draws = **~3.5 GPU-h**, or 1 seed = **~1.8 GPU-h**). Falsify if `pair_T_NK` and `CD56` stay flat vs `N165`.
- **Build cost:** ~15 LOC (`scripts/train_lf.py`).

### P3. Outer-Annulus Subtraction + `SuperBloom-L` `token` Pool / ConvNeXt `[GAP_all, GAP_center]`
- **Mechanism:** (a) Subtract per-image outer-annulus (`r > 48px`) median per channel in `GPUNorm`/`prep()` identically at train & eval. (b) Pass `global_pool='token'` for `vit_large_patch16_dinov3` (`bsccm/encoders.py:66`); concatenate `[GAP_all, GAP_center_2x2]` in `ConvNeXt` at native `128px` (no `dual_zoom=2` or `HierLymphHead`).
- **Why it moves the bottleneck:** Cuts peripheral drift (`slide_ctrl`), restores `SuperBloom-L`'s CLS token, and stops empty border pixels from diluting nuclear chromatin texture.
- **Expected gain:** `SuperBloom-L` `min8` `+0.03–0.05` (`0.372 -> 0.405–0.425`), `ConvNeXt` `slide_ctrl < 0.02`, `T vs NK`/`B` `+1–2 pp`.
- **Cheapest falsifier & GPU-h:** Stage-2 `SuperBloom-L` `token` vs `avg` (1 seed x 2 draws = **~1.5 GPU-h**); ConvNeXt-B Stage-2 annulus + center-pool (2 seeds x 2 draws = **~1.5 GPU-h**). Falsify if `slide_ctrl` stays `>= 0.03` or `CD123` drops.
- **Build cost:** ~30 LOC (`bsccm/encoders.py`, `bsccm/gpu_norm.py`, `scripts/train_lf.py`).

### P4. Cross-Family Source-OOF Distillation (`ConvNeXt <-> ViT-L`) + Per-Marker Ridge Blending
- **Mechanism:** Use strict source-OOF predictions (`--holdout-split`) from `N159+N165` (`ConvNeXt`) + `N161` (`SuperBloom-L`) + `N163` (`DinoBloom-L`) as `--pseudo` targets on the `~90%` unobserved `single:*` cells (`90–97%` for `CD19`), plus source-OOF per-marker Ridge blending at eval.
- **Why it moves the bottleneck:** Converts the `90%` unlabeled source draw into cross-family supervision (`r = 0.909–0.913`) and stops weak `ViT` `CD19` logits from dragging down `min8`.
- **Expected gain:** Student `min8` `+0.015–0.025`, calibrated ensemble `min8 > 0.455`, `mean8 > 0.692`.
- **Cheapest falsifier & GPU-h:** **0 GPU-h** for source-OOF Ridge fusion on existing checkpoints; **~1.5 GPU-h** for ConvNeXt-B Stage-2 `--pseudo` run (2 seeds x 2 draws). Falsify if student `min8 <= 0.4426`.
- **Build cost:** ~40 LOC (`scripts/train_lf.py` `--pseudo` orchestration).
