# N167 · Review: min8 and T/B/NK lymphocyte separation after 8 flat attempts

type: review · date: 2026-12-18 · status: done
goal_effect: pending · scale: review
project: BSCCM

## Goal
Autonomous stall review #3 (`STALL 8/5` since `N125`) diagnosing why `min8` plateaued at `0.4325–0.4444` (vs `0.80` target; bar `0.4478`) and `pair_T_NK` at `0.8718–0.8815` across `N159`–`N166`, and designing a Red-Team-hardened 3-item portfolio without request-walled `Aharoni 2025`.

## Plan
1. Zero-GPU-h diagnostics (`D1`–`D3`, `A1`–`A2`) quantifying source-draw FOV variance, within-FOV vs pooled `r`, and `GPUNorm` outer-annulus residuals.
2. Parallel autonomous literature, assumption-breaker, outsider, and Red-Team reports (`agents/`).
3. Synthesize `ideas.md` and launch portfolio `N168`–`N170`.

## Changes
- Executed `BSCCM_n167_diag_cc.py` and `BSCCM_n167_rt_audit_cc.py`.
- Collected 4 independent agent reports in `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/agents/` and synthesized `ideas.md`.
- Opened `N168` (`paradigm`), `N169` (`paradigm`), and `N170` (`module`).

## Evidence
- **Shared assumption across all 8 stalled attempts (`N159`–`N166`):** All 8 attempts kept `--lin-reg-auc-mult 0.0` (decoupling `model['reg']` from all lymphocyte/FOV upgrades), trained `reg` on unmasked `ONLY_GLOB` `CD19` spikes and uncorrected `v10` targets (`--fov-re 0`), left `~90%` unmeasured BSCCM source-draw entries un-distilled across families, and created `SuperBloom-L` without DINOv3 `global_pool='token'`.
- **Verified quantitative diagnostics (`BSCCM_n167_d1_fov_var.csv`, `BSCCM_n167_rt_audit.json`):**
  - `CD19` FOV negative-median baseline accounts for **`44.18%` (Draw 0) / `31.29%` (Draw 1)** of total variance (`76.81%`/`63.10%` of negative variance); `CD56` accounts for **`27.07%` / `25.00%`**.
  - `N159 ConvNeXt-B S2`: `CD19 r_within_fov = 0.6383` vs `r_pooled = 0.4426` (`r_fov_means = 0.0551`), `CD56 r_within_fov = 0.6223` vs `0.5323`, whereas `HLA-DR` (`0.5016` vs `0.4835`) and `CD123` (`0.6436` vs `0.6076`) are model-limited and `CD3` already reaches `0.8104` within FOV (`CD14 0.8668`, `CD16 0.9088`).
  - Red-Team ceiling check confirms `min8 >= 0.80` is statistically unreachable on uncorrected `v10` `CD19`/`CD56` (`K054` `0.749`/`0.763`; oracle `0.788` under `D1`), requiring user goal re-scoping alongside within-FOV / external progress.
  - `GPUNorm` outer-annulus (`r > 44 px`) residuals explain `R^2 = 0.0064` (`CD19`, `n=285`) and `0.0554` (`CD56`, `n=215`), so rewriting the SSL stem (`--annulus-sub`) is deferred.

## Outcome
**Closed (`N168`–`N170` Red-Team-hardened portfolio launched):** `N168` (`reg`-coupled `ONLY_GLOB` masking + selective `CD19`/`CD56` `--fov-re` `wd=0.0` + `--lin-reg-auc-mult 0.5` + `Cleanet HLA-DR` prior), `N169` (ViT-Large `lin` probability KL distillation onto unmeasured source-draw BSCCM cells), `N170` (`SuperBloom-L` `global_pool='token'` CLS fix + `reg`-coupled 4-corpus stack).

## Outputs
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/BSCCM_n167_diag_cc.py`
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/BSCCM_n167_rt_audit_cc.py`
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/{attempts,declined,diagnosis,ideas}.md`
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/agents/{lit_review,assumption_breaker,outsider,redteam}.md`
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/{BSCCM_n167_d1_fov_var,BSCCM_n167_rt_a1_within_fov}.csv`
- `.agent-research/results/N167-review-min8-and-t-b-nk-lymphocyte-separa/{BSCCM_n167_d2_d3_diag,BSCCM_n167_rt_audit}.json`

## Next
