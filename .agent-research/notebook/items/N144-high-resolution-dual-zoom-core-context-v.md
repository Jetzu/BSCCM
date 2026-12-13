# N144 · High-resolution dual-zoom core-context view and nonlinear MoE-prototype readout on shared latent h

type: exp · date: 2026-12-11 · status: done
goal_effect: improved · scale: module · value: 0.4128
project: BSCCM

## Goal
Break the fine sub-micron morphology (`B vs T`, `NK vs T`, `Baso/pDC vs Mono/Neutro`) & multimodal linear readout (`HLA-DR` spanning B+Mono+pDC) bottlenecks on ONE shared latent `h` by combining full `128x128` context with upsampled `64x64` cell-core view (`--dual-zoom 2`) and a nonlinear residual MLP / gated decoder from `h`.

## Plan
- **Primary Arm (`n144_dz2mlp`, 3 seeds x 2 dirs = 6 runs, `--time=01:00:00` across 2 `dc-hwai` nodes):**
  - Combines weight-tied `128x128` field context + upsampled `64x64 -> 128x128` cell core (`--dual-zoom 2`, `NF = 2048` shared latent `h`) with zero-initialized residual GELU-MLP heads (`ResMLPHead(2048, hidden=512, dropout=0.1)`, `--head-mlp 512`) on BOTH `reg` and `lin`, trained with `N137-A` regularization + winning `N142-A mlabel` recipe (`--lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0`).
- **Node-2 Free-Slot Ablation (`n144_dz2lin`, seed 0 x 2 dirs):** Same `--dual-zoom 2` + `N142-A` WITHOUT `--head-mlp` (`linear` head), isolating dual-zoom vs residual MLP on identical GPUs.
- **Baselines:** `n142a_mlabel_3s` (`bal_raw 0.6643`, `ens3 0.6747`, `pair_mean 0.9376`, `pair_b01 0.9263`, `mean8 0.6637`) and `n137a_reg_3s` (`min8 0.4072, HLA-DR 0.4762, CD123 0.5888`).
- **Kill criterion:** Fails to beat `n142a_mlabel_3s` on `bal_raw` / `macro_prauc` / `pair_mean` AND fails to lift `HLA-DR` / `CD123` / `CD19` (`min8` >= `0.407`).

## Changes
- **`bsccm/lineage.py`**: Added `ResMLPHead(in_dim, out_dim, hidden=512, dropout=0.1)` (exact-linear zero-init residual branch over LayerNorm + GELU on shared latent `h`).
- **`scripts/train_lf.py`**: Added `--head-mlp` (applies `ResMLPHead` to BOTH `reg` and `lin` heads from shared `h`), verified `23 passed in 30.38s` (`pytest`).
- **Jobs:** `15996842` (`BSCCM_N144_n1`), `15996843` (`BSCCM_N144_n2`) on `dc-hwai`, all 8 runs (`n144_dz2mlp` seeds 0,1,2 x 2 dirs + `n144_dz2lin` seed 0 x 2 dirs ablation) completed exit `0:0` (~44m each).

## Evidence
Scored by `.agent-research/results/N144-high-resolution-dual-zoom-core-context-v/BSCCM_score_n144_cc.py` (`BSCCM_n144_{scores,seeds,pairs,confusion,plot}.csv`):
- **Continuous alignment:** 3-seed `min8` (`CD19`) = **`0.4128`** (`s0 0.4277, s1 0.4182, s2 0.3926`; **`n144_ens3 0.4211`**, **`Plain-5 + n144 0.4257`**, `wf_mean8 0.7293`, `macro_prauc 0.6892`), `+0.0208` over `n142a` (`0.3920`) and exceeding `E14` bar `.411`, though within noise vs modern `ctrl_b400_3s` (`0.4096`) / `n137a_reg_3s` (`0.4072`). Trade-off: `CD123` dropped `0.5888 -> 0.5547` (`mean8 0.6594 vs 0.6637`).
- **6-Lineage Classification:** `n144_ens3 [lin]` achieved highest `[lin]` `macro_prauc` (**`0.6826`**, 3s `0.6759` vs `n142a 0.6780/0.6704`, `n137a 0.6803/0.6747`), `bal_raw 0.6554` (`n142a 0.6643`), `pair_mean 0.9336` (`ens3 0.9359`), `slide_ctrl 0.0361` (`ens3 0.0364`).
- **Seed-0 ResMLP vs Linear ablation (both `--dual-zoom 2`):** `n144_s0` (`--head-mlp 512`) beat `n144_dz2lin` (linear) on `min8` (`0.4277 vs 0.4013`), `[lin]` `bal_raw` (`0.6578 vs 0.6495`), `[lin]` `macro_prauc` (`0.6747 vs 0.6706`), and `slide_ctrl` (`0.0344 vs 0.0355`).

## Outcome
- **IMPROVED vs `GOAL.md best` (`0.4128` 3-seed mean, `ens3 0.4211`, `Plain-5 + n144 0.4257` vs `E14 0.376`, `bar 0.411`)** — note candidly that `0.4128` is within noise of modern plain ConvNeXt-B400 controls (`ctrl_b400_3s 0.4096`, `n137a_reg_3s 0.4072`), while trading off `CD123` (`-0.0431`) and `bal_raw` (`0.6554` vs `N142-A 0.6643`) for `+0.0208 CD19` and highest `[lin]` `macro_prauc` (`0.6826`). `STALL` reset `0/5`.

## Outputs
- `.agent-research/results/N144-high-resolution-dual-zoom-core-context-v/` (`BSCCM_score_n144_cc.py`, `BSCCM_n144_{scores,seeds,pairs,confusion,plot}.csv`, `BSCCM_jobs_n{1,2}_cc.txt`)
- `.agent-research/plots/min8_2026-12-13_0846.png`
- Runs `/p/scratch/hai_1421/bsccm/runs/n144_*`

## Next
- Deliver `BSCCM_N144_dualzoom_mlp` figure to `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`.
- Finish `N143` (OOF `Plain-5` dense distillation + LODO figure) and `N129` (`ConvNeXt-L` `b10` scoring + figure).
