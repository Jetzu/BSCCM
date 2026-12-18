# N171 · Zero-shot leave-one-dataset-out ablation across fully held-out cytometry datasets

type: exp · date: 2026-12-18 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Measure true **zero-shot cross-dataset generalization** by holding out entire cytometry corpora (`BBBC045` 100,105 cells across 13 donors, `LymphoMNIST` 16,000 test cells, `Cleanet A8` 5,215 `HD BM 2` cells, and `Guck RT-DC` 18,544 cells) completely unseen during Stage-1 training, ablating cumulative corpus breadth (`2 -> 3 -> 4 -> 5` datasets) on identical `ConvNeXt-Base` Stage-1 hyper-parameters (`b1to0` Draw 1 source only) plus `SuperBloom-L` (`4` corpora) and `DinoBloom-L` (`5` corpora).

## Plan
- **Hypothesis:** Multi-corpus shared-latent alignment builds genuine instrument- and donor-invariant morphology representations (not merely dataset-specific overfitting): adding `Cleanet A8` (`2 -> 3` corpora) and `LymphoMNIST` (`3 -> 4` corpora) improves pure zero-shot balanced accuracy and `T vs B` separation on completely unseen `BBBC045` (13 donors, zero training samples seen) and unseen `Guck RT-DC`, approaching the 5-corpus in-dataset reference (`n164`).
- **Ablation Arms (`BSCCM_n171_ablation_s1_cc.cmds`, 4 GPUs on 1 H100 node, ~1.5h, `b1to0` 2 seeds):**
  1. `n171_ab1_bs_ifc_s{0,1}_b10` (**2 corpora:** `BSCCM + S-BIAD452`; `Cleanet`, `LymphoMNIST`, `BBBC045`, `Guck` 100% unseen)
  2. `n171_ab2_bs_ifc_cl_s{0,1}_b10` (**3 corpora:** `BSCCM + S-BIAD452 + Cleanet`; `LymphoMNIST`, `BBBC045`, `Guck` 100% unseen)
  - Compared directly against identical-recipe `n159_s1_cnxb_s{0,1}_b10` (**4 corpora:** `+ LymphoMNIST`; `BBBC045` & `Guck` 100% unseen), `n161_s1_sbl_lymph` (`SuperBloom-L` 4 corpora), and `n164_s1_cnxb` / `n163_s1_dbl_lymph` (5 corpora including 11 `BBBC045` donors, evaluated on held-out `CRF186,CRF59`).
- **Pre-registered Keep / Kill Criterion:** Keep and report honestly as definitive leave-one-dataset-out evidence regardless of direction; success hypothesis confirmed if zero-shot `BBBC045` 4-class balanced accuracy or `LymphoMNIST` zero-shot `T vs B` AUROC increases from 2 -> 3 -> 4 corpora without target-dataset tuning or leakage.
- **Novelty vs prior work:** Prior external checks (`N149`–`N164`) always included held-out *donors* from datasets partially present in training; `N171` executes a strict **Leave-One-Dataset-Out (LODO-Dataset)** ablation on 100%-unseen corpora (`100,105`-cell `BBBC045`, `16,000`-cell `LymphoMNIST`, `5,215`-cell `Cleanet`, `18,544`-cell `Guck`).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N171 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N171 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N171-slug/ + external absolute paths -->

## Next
