# N167 Synthesis & Portfolio Ideas (Ranked by `P(success) × gain / cost`, Red-Team Audited)

## 1. Quantitative Verification (`BSCCM_n167_rt_a1_within_fov.csv`, `BSCCM_n167_rt_audit.json`, `BSCCM_n167_d1_fov_var.csv`)
- **`CD19` & `CD56` are overwhelmingly FOV-pedestal capped on `v10`:** On `N159 ConvNeXt-B S2`, cross-draw `r_within_fov` reaches **`0.6383`** on `CD19` (vs `r_pooled = 0.4426`, `r_pooled_ge3 = 0.4240`; `r_fov_means = 0.0551`!) and **`0.6223`** on `CD56` (vs `0.5323`; `r_fov_means = 0.3741`). By contrast, `HLA-DR` (`0.5016` vs `0.4835`) and `CD123` (`0.6436` vs `0.6076`) are genuinely model-limited, and `CD3` already crosses `0.8104` within FOV (`CD14 0.8668`, `CD16 0.9088`).
- **Outer-annulus check (`A2`):** After `GPUNorm`, outer-annulus (`r > 44 px`) 23-LED medians explain only `R^2 = 0.0064` of `CD19` residuals (`n=285`) and `0.0554` of `CD56` (`n=215`) — validating Red-Team's critique against rewriting the SSL input stem (`--annulus-sub`) or pooling (`--center-roi`).
- **Root failure diagnosed across `N159`–`N166`:** Every run set `--lin-reg-auc-mult 0.0` (decoupling `model['reg']` from all consensus-gate, hard-negative, and multi-corpus lymphocyte upgrades), trained `reg` on `128+17` `ONLY_GLOB` `CD19` FOV spikes (`44.2%/31.3%` FOV variance), set `--fov-re 0` (leaving MSE corrupted by FOV pedestals), omitted `wd=0.0` on `TrainAdapters`, and averaged `SuperBloom-L` (`global_pool='avg'` instead of DINOv3's `[CLS]` `token`) uniformly against `ConvNeXt`.

---

## 2. Chosen Portfolio (`N168`–`N170`: 2 `paradigm`, 1 `module`; ~14 GPU-h total)

1. **`N168` (`paradigm`, ~2 GPU-h) — Reg-Coupled Consensus FOV Masking + Selective `CD19`/`CD56` `--fov-re` (`wd=0.0`) + Hard-Negative `reg` Ranking + `Cleanet HLA-DR` Prior (`ConvNeXt-B` S2)**
   - *P(success) × gain / cost:* Highest (`~0.85`).
   - *Mechanism:* Warm-start 5-ep Stage-2 BSCCM equivariant polish from `N159` Stage-1 checkpoints, (a) masking `ONLY_GLOB` (`pg & ~pw`) spikes on sparse markers out of BOTH `m_bin` (`lin`) and `Mk` (`reg`) (`--reg-mask-only-glob 1`, avoiding `ONLY_GLOB -> 0` `reg`-vs-`lin` conflict); (b) enabling `TrainAdapters` (`--fov-re 0.5 --fov-re-targets single:CD19,single:CD56` with `wd=0.0` on `readout.`) *only* on high-FOV-noise `CD19`/`CD56` so `CD123`/`HLA-DR`/`CD14`/`CD16` stay unshrunk; (c) coupling `reg` to `lin`'s hard-negative lymphocyte ranking (`--lin-reg-auc-mult 0.5`); and (d) adding `Cleanet HLA-DR` co-expression prior (`--coexp-w 0.25`).
   - *Expected gain:* `CD19`/`min8` `+0.015–0.030`, `HLA-DR` `+0.015–0.025`, `CD56` `+0.015–0.025` without harming `CD123` or `T/B/NK`.

2. **`N169` (`paradigm`, ~2.5 GPU-h) — Cross-Family ViT-Large `lin` Logit Distillation (`--lin-pseudo`) onto Unmeasured Source-Draw BSCCM Cells (`ConvNeXt-B` S2)**
   - *P(success) × gain / cost:* High (`~0.75`).
   - *Mechanism:* Instead of distilling ViT `reg` (which trails `N159` on 7/8 markers), run frozen orthogonal 304M ViT-Large models (`N161 SuperBloom-L` + `N163 DinoBloom-L`) strictly on **source-draw training cells (`tr`, zero test-draw cells)** to export averaged 6-lineage `L_lin` logits (`--lin-pseudo`), and distill softmax probabilities (`tau=2.0, w=0.35`) via KL loss across all ~160k source-draw cells on top of the `N168` `reg`-coupled stack. Transfers ViT `T/B/NK` geometry (`bal3 +9.1 pp`, `LymphoMNIST 97.1%`) into ONE `ConvNeXt-B` model while keeping `ConvNeXt` continuous calibration.
   - *Expected gain:* `T vs NK` / `bal3_clean` `+2–4 pp`, `NK`/`B` recall up, preserving or lifting `min8`.

3. **`N170` (`module`, ~9 GPU-h) — `SuperBloom-L` (`global_pool='token'`) Fixing DINOv3 `[CLS]` Token Pooling + `N168` Reg-Coupled Stack (4-Corpus S1 -> S2)**
   - *P(success) × gain / cost:* High (`~0.70`, essential cross-family upgrade).
   - *Mechanism:* `bsccm/encoders.py:66` created `vit_large_patch16_dinov3` without `global_pool='token'`, silently discarding DINOv3's `[CLS]` + register representation in favor of `'avg'` over empty background patches. Pass `global_pool='token'` (`--vit-pool token`) trained on `N161`'s 4-corpus lymphocyte stack (`BSCCM + S-BIAD452 + Healthy Cleanet + LymphoMNIST`) paired with `--reg-mask-only-glob 1 --fov-re 0.5 --fov-re-targets single:CD19,single:CD56 --lin-reg-auc-mult 0.5`, followed by 5-ep Stage-2 BSCCM polish (`2 seeds x 2 draws = 4 GPUs` on 1 node).
   - *Expected gain:* `SuperBloom-L` `min8` `+0.02–0.05` (`0.372 -> 0.39–0.42+`), `pair_T_NK` `+0.01–0.025`, stronger Cross-Family Super-Ensemble.

## 3. Parked / Rejected Ideas
- **Parked in `TODO.md`:** Source-OOF nonlinear `E[y|z]` calibration (`Outsider P5`), `NKT` multi-label decomposition, Phase <-> Darkfield I-JEPA SSL (`Outsider P4`), LED-only `--annulus-sub` (`R^2 <= 0.055`).
- **Rejected by Red-Team / `N167`:** `--fov-re` on all 13 targets (`CD14/CD16` shrinkage), `ONLY_GLOB -> 0` (fights `reg` MSE on high-`Y` spikes), `exclude_nkt` (removes BSCCM `CD56+` NKT signal), `guck` pack (`N149` degradation & 10x RT-DC deformability oversampling), `--center-roi` (`CD123` surround risk), distilling ViT `reg` predictions (`trails N159 on 7/8 markers`).
