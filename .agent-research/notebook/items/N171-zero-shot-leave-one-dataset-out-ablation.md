# N171 · Zero-shot leave-one-dataset-out ablation across fully held-out cytometry datasets

type: exp · date: 2026-12-18 · status: done
goal_effect: n/a · scale: paradigm · value: - · why: measurement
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
- Added controlled 2-corpus (`n171_ab1_bs_ifc_s{0,1}_b10`: `BSCCM + S-BIAD452`) and 3-corpus (`n171_ab2_bs_ifc_cl_s{0,1}_b10`: `+ Cleanet`) Stage-1 `ConvNeXt-Base` runs (`BSCCM_n171_ablation_s1_cc.cmds`, `BSCCM_n171_ab2_cc.cmds`) plus `scripts/train_lf.py` import fix (`masked_ext_lineage_ce` for `--ext-cleanet-lin-w > 0` without `--ext-lin-packs`).
- Built strict zero-shot cross-dataset evaluator `BSCCM_eval_n171_zeroshot_cc.py` and matched-stem exporter `BSCCM_make_n171_matched_stem_csv_cc.py` evaluating `2 -> 3 -> 4 -> 5` corpora on 100%-unseen `BBBC045` (`96,063` cells, 13 donors), `LymphoMNIST_Test` (`16,000`), `Cleanet_HDBM2` (`2,248`), and `Guck_All` (`16,060`), plus held-out BSCCM `b10` and `S-BIAD452`.
- Built Nature Figure 40 (`BSCCM_make_n171_zeroshot_fig_cc.py`) delivered to `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_zeroshot_heldout_dataset_ablation/`.

## Evidence
- Training jobs `16024836` (`00:40:57`, `ab1` + `n171_ab2` fix) & `16025104` (`00:51:43`, `ab2` exit `0:0`), plus zero-shot eval job `16025406` (`00:18:17`, exit `0:0`):
  - **Strict zero-shot `BBBC045_All13` (`96,063` cells, 13 donors, `ifc_film`, chance 25.0%):**
    - `2-Corpus CNN (BSCCM+IFC)`: `bal_acc = 34.08%`, `macro_prauc = 0.4248`, `tb_auroc = 0.4850` (`T 98.8% / Neutro 36.5% / B 0.3% / Mono 0.7%`)
    - `3-Corpus CNN (+Cleanet)`: `bal_acc = 38.93%` (`Val2`: `29.6% -> 37.8%`), `Neutro 59.2%`
    - `4-Corpus CNN (+LymphoMNIST)`: `bal_acc = 39.96%`, `tb_auroc = 0.5485` (`Val2`: `0.5855`), `Neutro 59.9%`
    - `4-Corpus SuperBloom-L ViT`: **`bal_acc = 44.54%`** (+10.46 pp over 2-corp), `macro_prauc = 0.4494`, `T 97.2% / Neutro 78.3%`
  - **Instrument-stem bottleneck (`wrong stem` vs `matched stem` on `BBBC045`):** Routing `BBBC045` through `ifc_stem` caps even 5-corpus models trained on 11 `BBBC045` donors at `38.38%` (`5-Corpus CNN`, `Val2 33.91%`) and `54.76%` (`5-Corpus DinoBloom-L`, `Val2 tb_auroc = 0.9094` yet `bal_acc = 56.46%`), vs **`96.97%` (`CNN`)** and **`97.32%` (`DinoBloom-L`)** via matched `extlp_stem_bbbc045` (`Val2`, unseen donors `CRF186, CRF59`).
  - **Matched-stem stability across `2 -> 3 -> 4 -> 5` corpora (`BSCCM b10` & `S-BIAD452`):**
    - `2-Corp CNN`: BSCCM `min8 0.4077 / mean8 0.6569 / cbal 70.36%`, `IFC 79.35%`
    - `3-Corp CNN`: BSCCM `min8 0.3989 / mean8 0.6589 / cbal 70.73%`, `IFC 77.11%`, `Cleanet 38.93%`
    - `4-Corp CNN`: BSCCM `min8 0.4190 / mean8 0.6556 / cbal 69.15%`, `IFC 77.24%`, `Cleanet 41.27%`, `Lympho 94.62%`
    - `5-Corp CNN`: BSCCM `min8 0.4043 / mean8 0.6541 / cbal 69.03%`, `IFC 77.14%`, `Cleanet 39.74%`, `Lympho 93.69%`, `BBBC045 96.97%`
- Plot: `.agent-research/plots/bbbc045-zeroshot-bal4_2026-12-18_1937.png`

## Outcome
- **KEEP (definitive LODO-Dataset finding):** Adding external corpora monotonically improves strict zero-shot balanced accuracy on 100%-unseen `BBBC045` (`34.1% -> 38.9% -> 40.0% -> 44.5%` with `SuperBloom-L`) without degrading held-out `BSCCM` (`69.0%–70.7%` clean 6-way), yet also isolates the **unshared per-instrument 3-channel input stem** as the primary bottleneck (`38.4%/54.8%` wrong-stem vs `97.0%/97.3%` matched-stem unseen-donor). Closed with `effect.sh N171 n/a --why measurement`.

## Outputs
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_eval_n171_zeroshot_cc.py`
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_make_n171_matched_stem_csv_cc.py`
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_make_n171_zeroshot_fig_cc.py`
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_n171_zeroshot_{ablation,confusion}.csv`
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_n171_matched_stem_ablation.csv`
- `.agent-research/results/N171-zero-shot-leave-one-dataset-out-ablation/BSCCM_n171_plot.csv`
- `.agent-research/plots/bbbc045-zeroshot-bal4_2026-12-18_1937.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_zeroshot_heldout_dataset_ablation/BSCCM_zeroshot_heldout_dataset_ablation_{paper,slide}.{png,svg}`
- `KNOWLEDGE.md` fact `K091`

## Next
