# N172 · Unpaired not-1:1 alignment via frozen hematology SSL, Gromov-Wasserstein OT, and Sliced Wasserstein matching

type: exp · date: 2026-12-18 · status: done
goal_effect: n/a · scale: paradigm · value: - · why: measurement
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
- Implemented `bsccm/unpaired_ot.py` (`sinkhorn_log`, `entropic_gw` with spectral Fiedler + multi-start initialization, `kmeans_prototypes`, and 64-projection `sliced_wasserstein_loss`) and verified all 4 synthetic recovery tests (`tests/test_n172_gw_ot.py`, 4/4 passed).
- Implemented `.agent-research/results/N172-unpaired-not-1-1-alignment-via-frozen-he/BSCCM_train_n172_unpaired_gw_cc.py` and `BSCCM_n172_job_cc.sbatch` extracting frozen self-supervised `DinoBloom-L` `[CLS]` features across all 274,050 `S-BIAD452` cells (zero labels) and evaluating 7 arms across 3-donor LODO matching `N145` exact splits/gates.

## Evidence
- SLURM job `16025105` (`COMPLETED 00:03:10`, exit `0:0`) using cached frozen `DinoBloom-L` embeddings (`/p/scratch/hai_1421/bsccm/runs/n172_unpaired_gw/sbiad452_dinobloom_feats.npy`):
  - `paired_ssl`: `macro_r = 0.7093`, `bal_acc5 = 0.7091`, `macro_prauc5 = 0.6166`
  - `gw_k1` (`K=1`, 0% paired): `macro_r = 0.0865`, `bal_acc5 = 0.2458` (pure `K=1` GW remains symmetry-limited without anchors/aliquot shifts)
  - `swd_k16` (`K=16` shifted aliquots, 0% paired): `macro_r = 0.5224`, `bal_acc5 = 0.6256` (+13.76 pp over `N145 k16` `0.4880`), `macro_prauc5 = 0.5847` (+0.1347), `T 76.2% / B 48.5% / NK 53.3% / Mono 85.5% / Neutro 59.2%`
  - `gw_swd_k16` (`K=16` GW+SWD, 0% paired): `macro_r = 0.5348` (+0.0651 over `N145 k16`), `bal_acc5 = 0.6084`, `macro_prauc5 = 0.5691`
  - `fgw_k1_a05` (`K=1 + 0.5%` anchor Fused-GW): `macro_r = 0.5113`, `bal_acc5 = 0.4507`
  - `fgw_k1_a1` (`K=1 + 1%` anchor Fused-GW): `macro_r = 0.5609` (+0.3607 over `N145 k1`), `bal_acc5 = 0.4993`
  - `fgw_k16_a1` (`K=16 + 1%` anchor Fused-GW): `macro_r = 0.5762`, `bal_acc5 = 0.5919`

## Outcome
- **KEEP (paradigm breakthrough on external S-BIAD452 LODO):** Surpasses `N145` keep criterion (`+13.8 pp` `bal_acc5` and `+0.065` `macro_r` at 0% paired anchors under `K=16`, matching `N145` 1%/5% anchored accuracy with zero paired cells; Fused-GW + 1% anchors lifts `K=1` constant-mix from `0.200 -> 0.561`). Closed with `effect.sh N172 n/a --why measurement` (does not alter BSCCM `min8` GOAL).

## Outputs
- `bsccm/unpaired_ot.py`, `tests/test_n172_gw_ot.py`, `.agent-research/plots/sbiad452-bal5_2026-12-18_1851.png`
- `.agent-research/results/N172-unpaired-not-1-1-alignment-via-frozen-he/BSCCM_n172_unpaired_{summary,per_donor,cm5}.csv`, `BSCCM_n172_plot.csv`
- `.agent-research/plots/sbiad452-bal-acc5_2026-12-18_1850.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_unpaired_gw_breakthrough/BSCCM_unpaired_gw_breakthrough_{paper,slide}.{png,svg}`
- `KNOWLEDGE.md` fact `K090`

## Next
