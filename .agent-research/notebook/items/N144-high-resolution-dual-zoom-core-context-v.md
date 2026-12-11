# N144 · High-resolution dual-zoom core-context view and nonlinear MoE-prototype readout on shared latent h

type: exp · date: 2026-12-11 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Break the fine sub-micron morphology (`B vs T`, `NK vs T`, `Baso/pDC vs Mono/Neutro`) & multimodal linear readout (`HLA-DR` spanning B+Mono+pDC) bottlenecks on ONE shared latent `h` by combining full `128x128` context with upsampled `64x64` cell-core view (`--dual-zoom 2`) and a nonlinear residual MLP / gated decoder from `h`.

## Plan
- **Stage 1 (<0.1 GPU-h / CPU frozen-`h` probe):** Extract pooled features `H` (`--dump-features 1`) from `n137a_reg_s0_*` (or best `N142` checkpoint) and compare linear vs residual MLP (`LayerNorm + GELU`) vs MoE readout on held-out test split (`min8`, `HLA-DR`, 6-lineage `bal_acc6`, `macro_prauc`).
- **Stage 2 (End-to-End Dual-Zoom 2 + Nonlinear Readout on `N137-A` + `N142` best lineage recipe, 3 seeds x 2 dirs):**
  - `--dual-zoom 2` feeds BOTH full `128x128` field context and center `64x64 -> 128x128` cell core through the weight-tied `convnext_base B400` encoder -> concatenated `2048-d` shared latent `h`, isolating sub-micron chromatin/granule cues while suppressing adjacent-cell bleed.
  - Decode BOTH `reg` (13 markers) and `lin` (lineage logits) from `h` using residual `ResMLPHead(NF, hidden=512)` (still strictly one shared latent `h` per `GOAL.md`).
- **Baselines:** `N142` single-scale winner + `n137a_reg_3s` (`min8 0.4072, HLA-DR 0.4762, wf_min8 0.4961`).
- **Kill criterion:** If Stage-1 frozen probe + Stage-2 end-to-end `dual-zoom 2` + residual MLP fails to beat single-view `N142` on BOTH 6-lineage `bal_raw`/`macro_prauc` (`+0.015`) AND `HLA-DR`/`CD19` (`>= n137a`), retire `dual-zoom 2` + `ResMLP`.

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
