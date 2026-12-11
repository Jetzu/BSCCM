# N144 · High-resolution dual-zoom core-context view and nonlinear MoE-prototype readout on shared latent h

type: exp · date: 2026-12-11 · status: open
goal_effect: pending · scale: module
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N144 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N144 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N144-slug/ + external absolute paths -->

## Next
