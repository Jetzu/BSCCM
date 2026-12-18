# N167 Diagnosis Red-Team Audit

**Verdict:** `diagnosis.md` identifies real data pathologies (`D1`–`D3`), yet its stack (`--fov-re`, `ONLY_GLOB -> 0`, `exclude_nkt`, `guck`, `--annulus-sub`, `--center-roi`, `--pseudo`) has code/experimental contradictions, repeats refuted `N061`/`N149`/`N160` ideas, and **cannot reach `min8 >= 0.80` on uncorrected `targets_v5cx_v10.npz`**.

## 1. Failure Modes, Leaks, `min8` Risks & Stage-1/2 Conflicts

1. **`--fov-re 0.05` (`bsccm/heads.py:136-176`, `scripts/train_lf.py:1498-1519`):**
   - Already flat in `N061` (`--fov-re 1.0`, `n060_per_target.csv`): `CD19` `+0.0093` (`0.3204 -> 0.3297`), `CD56` `+0.0009`, `HLA-DR` `-0.0033`, `GOAL` `0.6740` vs `0.6706`.
   - `TrainAdapters` allocates unused `delta`/`shift` tensors (`heads.py:147-148`), and `train_lf.py:976` does not exempt `readout.` from AdamW `wd=0.05`. With `~4.5` cells/FOV on Draw-0 `CD19` (`12,768/2,859`), `penalty()` + `wd=0.05` shrink `offset` across ~500 steps/epoch vs ~4–5 MSE updates, while on `CD14`/`CD16` unselective `--fov-re` absorbs true FOV density variance.
   - Stage-1/2 conflict: `init_trunk_from` (`line 920`) drops `readout.`, so Stage-1 (`--fov-re 0`) bakes FOV pedestals into `enc`/`reg`; `--fov-re > 0` in Stage-1 mismatches `fwd_ifc` (`line 1058`) and `fwd_cleanet` (`line 1168`) (no `readout`), while `lin_reg_auc_mult` (`line 1592`) and `--pseudo` (`line 1561`) supervise raw `p`.

2. **`ONLY_GLOB -> 0`, `exclude_nkt`, `guck` (`bsccm/lineage.py:84-137`, `bsccm/ext_lineage.py`):**
   - **`ONLY_GLOB -> 0` contradicts `reg` & its falsifier:** In `BSCCM_best_lymphocyte_confusion_cc.csv`, `N159+SBL2` `B -> Neutro` is `18.97%` on `Global Gates` vs `3.85%` on `Clean FOV Gates` (`N158`: `6/7` b10 and `2/2` b01 errors are `ONLY_GLOB` test spikes). Better Neutro rejection keeps `global B -> Neutro >= 15%`. In training, setting `y_B = 0` while `reg` (`--lin-reg-auc-mult 0.0`) regresses those `128+17` cells to `Y[CD19] > 0.925` creates a `lin`-vs-`reg` gradient conflict and turns real B cells in B-rich FOVs (`cnt >= 3`) into hard `y_B = 0` false negatives (`pos_w_cap=35`, `hard_neg_tau=0.5`).
   - **`exclude_nkt` hurts BSCCM alignment:** `_ifc_5lin_matrix` (`lineage.py:132`) labels `4,178` NKT cells (`36.0%` of `CD56+`, `5.2%` of `CD3+`) as `T` + high `CD56`. On single-stained BSCCM, NKT cells on the `CD56` slide *are* `y_NK = 1` and high `CD56`. Masking NKT from S-BIAD452 `CD56` MSE removes valid NKT signal, while pure-BSCCM `E14` (`0.8764`) and `N144` (`0.8868`) already hit `pair_T_NK ~ 0.88`.
   - **`guck` failed in `N149` (`K074`):** `n149_s2_cnxb_ens3` trailed `N148`/`N159` on `min8` (`0.4101` vs `0.4258`/`0.4426`), `pair_T_NK` (`0.8654`), and `clean_bal` (`0.6791`). `guck` (`split1` has `10` NK cells) is deformed BF RT-DC with zero regression labels, and `ExtLineagePack.sample_batch` (`bs//6`) oversamples `431` NK and `199` Baso RT-DC shapes ~10x.

3. **`--annulus-sub` & `--center-roi` (`BSCCM_n167_diag_cc.py:70-108`):**
   - **`D2` skipped `GPUNorm`:** `BSCCM_n167_diag_cc.py:91` divided raw `led_array.npy / s_c` without `-30`, `/ backgrounds_p50`, `/ slide_scale`, or `log()`. With `GPUNorm` on the same 778 cells / 10 slides, `outer_annulus` slide acc is `77.5%` (`core`: `42.2% -> 31.8%`).
   - Still risky: (a) `N165` lowered `slide_ctrl` (`0.0330 -> 0.0294`) yet `min8` fell (`0.4426 -> 0.4347`). (b) SSL weights, ViTs, Stage-1, and external 3-ch packs lack annulus subtraction; `dpc` phase (ch 24) was omitted in `D2`; and `+-4px` `torch.roll` shifts push large-cell halos into `r > 44px`. (c) On `128px` ConvNeXt-B (`stride 32`), the `4x4` map's center `50%` (`2x2`) already has full-crop receptive fields; upweighting center `2x2` mimics `dual_zoom=2`, which hurt `CD123` (`0.6474 -> 0.5691`, `N144`) and `min8` (`0.4160`, `N160`) by losing peripheral darkfield `CD123` cues (`K014`).

4. **`--pseudo` (`N161 + N163 -> ConvNeXt-B`, `scripts/train_lf.py:451-466, 1559-1561`):**
   - **Teachers trail the student:** In `BSCCM_n159_n164_scores.csv`, `N161`/`N163` trail `N159` on **7/8 markers**, including **5/6 "clean" markers**: `HLA-DR` (`0.4798/0.4709` vs `0.4835`), `CD123` (`0.5562/0.5868` vs `0.6076`), `CD3` (`0.7750/0.7638` vs `0.7941`), `CD14` (`0.8343/0.8360` vs `0.8438`), `CD16` (`0.8973/0.8984` vs `0.9016`); only `N161` `CD45` leads (`+0.0062`). `--dump-train-preds` (`line 1433`) exports `reg` `P`, not `lin`.
   - `train_lf.py:461` hardcodes `--pseudo` across **all 11 common-11 targets** (contaminating `CD19`/`CD56` with `0.37/0.39` ViT predictions), and `line 1561` supervises raw `p` (bypassing `readout`), re-injecting ViT FOV pedestals and collapsing diversity (`K049`).

## 2. Is `min8 >= 0.80` Reachable on Uncorrected `targets_v5cx_v10.npz`?

**No.** `K054` (`BSCCM_per_marker_ceiling_cc.csv`) unstained-null reliability caps `CD19` at **`r_max = 0.749`** (`b10 0.873`, `b01 0.625`; conservative `0.421`) and `CD56` at **`0.763`** (`b10 0.727`, `b01 0.799`; conservative `0.238`). Under `D1` alone (`44.18%`/`31.29%` FOV negative-median variance; `60.8%`/`47.3%` `split-2` FOV share in `BSCCM_e14_decomp_cc.csv`), because test-FOV pedestals are image-unpredictable (`R^2 <= 0.03`, `K028`/`K043`), an oracle with `r_within_FOV = 1.0` is bounded by `(sqrt(0.5582) + sqrt(0.6871))/2 = 0.788 < 0.80`. Training `--fov-re` cannot predict test-FOV pedestals in `Yt`.

## 3. Simpler Explanation for `N159`–`N166`

1. **`reg` was decoupled from all `N159`–`N166` upgrades:** Every run set `--lin-reg-auc-mult 0.0`, so consensus gating, hard-neg AUROC, `lin_af_decorr`, `LymphoMNIST`, `BBBC045`, `cleanet_lin`, and `lymph_proj` trained only `lin`/`lymph_proj`, leaving `ResMLPHead` `reg` on unweighted, uncleaned `v10` MSE (`128+17` `ONLY_GLOB` spikes) while diluting trunk gradients (`CD123` `0.653 -> 0.608`, `min8` down in `N160–N166`).
2. **`CD19` hits the `v10` FOV ceiling** (`~0.55–0.75`), compounded by `b01` `split-2` small-`n` noise (`10` global / `6` clean `CD19+` cells, `seed sd = 0.0175`).

## 4. Stress-Tests & Sharper Modifications

1. **`v10` Ceiling & `reg`-vs-`lin` Audit (`0 GPU-h`):** On saved `N159`/`N159+SBL2` `split-2` predictions, compare `r_within_fov` vs `r_pooled` (`CD19`/`CD56`) and fit linear Ridge from frozen `N159` `H` to cleaned `CD19`/`CD56`. *Gain:* Separates `v10` test-FOV variance from `reg` decoupling. *Falsifier:* If `r_within_fov(CD19) >= 0.70` while `r_pooled ~ 0.44`, `v10` test-FOV noise is proven blocking and `GOAL.md` needs a within-FOV/cleaned bar.
2. **Reg-Coupled Consensus Masking + Selective `--fov-re` (`~1.5 GPU-h`):** On `N159` Stage-2 (`1` seed x `2` draws), mask `ONLY_GLOB` out of `Mk` for `CD19/CD56/CD3/CD123` MSE (not `ONLY_GLOB -> 0`), set `--lin-reg-auc-mult 0.5`, and apply `--fov-re 0.5` (`wd=0.0` on `readout`) *only* to `CD19`/`CD56`. *Gain:* `+0.015`–`+0.030` on `CD19`/`CD56` without hurting `CD123`. *Falsifier:* Kill if `CD19`/`CD56` gain `< +0.015` or `CD123` drops `> 0.01`.
3. **Residual Drift Check + LED-Only `--annulus-sub` (`~0.1h CPU + 1.5 GPU-h`):** Regress `N159` `CD19`/`CD56` errors on `GPUNorm` `r > 44px` medians (`0 GPU-h`); only if `R^2 > 0.05`, run `b1to0` Stage-2 with `--annulus-sub` on LED channels only (no `dpc`, no `CenterROIFusion`). *Falsifier:* Skip if `R^2 <= 0.05`; kill if `b1to0 min8`/`CD123` trails `N159`.
4. **Distill ViT `lin` Logits (Not ViT `reg`) (`~1.5 GPU-h`):** Distill `N161+N163` `lin` `T/B/NK` probabilities onto `~85%` unmeasured BSCCM `tr` cells with `--lin-reg-auc-mult 0.5` (keeping `reg` on BSCCM labels or `N159` `reg`). *Gain:* Captures ViT `T/B/NK` (`bal3 +9.1 pp`) without ViT's weaker `CD19`/`CD123` regression (`0.37`/`0.56`). *Falsifier:* Kill if `min8` or `pair_T_NK` fails to exceed `N159` (`0.4426`/`0.8718`).
