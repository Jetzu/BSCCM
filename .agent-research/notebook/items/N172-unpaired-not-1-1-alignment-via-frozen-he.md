# N172 · Unpaired not-1:1 alignment via frozen hematology SSL, Gromov-Wasserstein OT, and Sliced Wasserstein matching

type: exp · date: 2026-12-18 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Break the unpaired not-1:1 bottleneck from `N145` (`K=1` constant mix failed at `macro_r = 0.200`, `bal_acc5 = 28.0%`; `K=16` shifted aliquots reached `0.470 / 48.8%`) by initializing cell morphology with frozen in-domain **hematology self-supervised representations (`DinoBloom-L`, zero labels)** and aligning geometry + multivariate fluorescence marginals via **Entropic Gromov-Wasserstein Optimal Transport (`GW`)**, **Fused-GW (`FGW` with 0.5%–1% anchors)**, and **9D Sliced Wasserstein Distribution Matching (`SWD`)**.

## Plan
- **Hypothesis:** In `N145`, randomly initialized `ConvNeXt` failed under `K=1` unpaired constant-mix because pixel CNN gradients lack semantic geometry without paired labels. Frozen `DinoBloom-L` `[CLS]` features already cluster leukocytes by morphology with zero fluorescence supervision; therefore:
  1. **Entropic Gromov-Wasserstein OT (`gw_k1`)** can align unsupervised morphology prototypes directly to fluorescence prototypes purely from metric-space isomorphism (with ZERO paired cells and `K=1` constant mix) OR solve the `K=16` shifted-aliquot problem cleanly (`gw_swd_k16`).
  2. **Multi-D Sliced Wasserstein matching (`SWD`, 64 projections)** + tiny anchor sets (`0.5%` / `1%` via Fused-GW `fgw_k1_a05`, `fgw_k1_a1`, `fgw_k16_a1`) can break any symmetric cluster permutation ambiguities and achieve near-paired accuracy.
- **Baselines (`N145`, exact same 3-donor `S-BIAD452` LODO split & `SE.gate` 5-lineage eval):**
  - `paired`: `macro_r = 0.695`, `bal_acc5 = 72.9%`
  - `k1` (unpaired `K=1`): `macro_r = 0.200`, `bal_acc5 = 28.0%`
  - `k16` (unpaired `K=16`): `macro_r = 0.470`, `bal_acc5 = 48.8%`
  - `k16_a1` (`K=16 + 1%` anchor): `macro_r = 0.633`, `bal_acc5 = 62.3%`
- **Pre-registered Keep / Kill Criterion:**
  - Keep if `N172` improves over `N145` by **`>= +0.10` `macro_r`** or **`>= +10 pp` `bal_acc5`** on pure `K=1` (`gw_k1` vs `0.200/28.0%`) OR pure `K=16` (`gw_swd_k16` vs `0.470/48.8%`) OR `K=1 + 1%` anchor (`fgw_k1_a1 >= 65%` bal_acc5), verified with zero test-donor leakage and passing `tests/test_n172_gw_ot.py` unit tests before submission.
  - Kill if all unpaired `N172` arms fail to beat `N145` by those margins.
- **Novelty vs prior work:** First application of frozen hematology foundation features (`DinoBloom-L`) coupled with Entropic/Fused Gromov-Wasserstein prototype OT + multi-dimensional Sliced Wasserstein matching on unpaired not-1:1 cytometry (`BSCCM`/`S-BIAD452` benchmark).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N172 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N172 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N172-slug/ + external absolute paths -->

## Next
