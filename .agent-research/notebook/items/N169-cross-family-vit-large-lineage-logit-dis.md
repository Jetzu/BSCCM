# N169 · Cross-family ViT-Large lineage logit distillation onto unmeasured source-draw BSCCM cells (ConvNeXt-B)

type: exp · date: 2026-12-18 · status: done
goal_effect: flat · scale: paradigm · value: 0.4447
project: BSCCM

## Goal
Cross-family knowledge distillation from frozen orthogonal 304M ViT-Large teachers (`N161 SuperBloom-L` + `N163 DinoBloom-L`, averaging 4 checkpoints' source-draw `L_lin` logits via `--dump-train-preds`, strictly zero test-draw data) onto all ~160k source-draw BSCCM cells (`--lin-pseudo`) of a single `ConvNeXt-Base` Stage-2 student paired with `N168`'s `reg`-coupled stack.

## Plan
- **Hypothesis (`N167` Red-Team Diagnosis):** `N161` & `N163` ViT-Large backbones trail `N159` on 7/8 continuous markers, so distilling ViT `reg` hurts regression, whereas their `lin` heads lead on orthogonal `T/B/NK` geometry (`bal3 +9.1 pp`, `LymphoMNIST 97.1%`). Distilling averaged 4-teacher ViT `lin` softmax probabilities (`tau=2.0, w=0.35`) into `model['lin']` across all ~160k source-draw cells (coupled to `reg` via `--lin-reg-auc-mult 0.5`) transfers ViT lymphocyte discrimination into a single `ConvNeXt-B` model while keeping `ConvNeXt` calibration.
- **Baselines:** `N159` (`bal = 0.6680`, `clean_bal = 0.7057`, `bal3 = 0.7301`, `min8 = 0.4426`), `N168` (`reg`-coupled `ConvNeXt-B` without ViT `lin-pseudo`).
- **Runs (`BSCCM_n169_dump_{sbl,dbl}_cc.cmds` ~2 min, then `BSCCM_n169_s2_cnxb_cc.cmds`, 2 seeds x 2 draws = 4 GPUs on 1 H100 node, ~2.5 GPU-h):**
  `n169_s2_cnxb_s{0,1}_{b10,b01}` warm-started from `n159_s1_cnxb_s{0,1}_{b10,b01}/ckpt.pt` with exact `N168` recipe PLUS `--lin-pseudo <4 ViT S2 train_preds.npz on source draw> --lin-pseudo-w 0.35 --lin-pseudo-tau 2.0`.
- **Pre-registered Keep / Kill Criterion:**
  - Keep if `n169_s2_cnxb_ens2` improves `clean_bal` (`> 0.712`) OR `bal3` (`> 0.735`) OR `pair_T_NK` (`> 0.878`) over both `N159` and `N168`, with `min8 >= 0.438` and `slide_ctrl <= 0.038`.
  - Kill if it fails to beat `N168` on classification metrics or drops `min8 < 0.435`.
- **Novelty vs prior work:** First inductive cross-family (`ViT-Large -> ConvNeXt-B`) categorical lineage-logit distillation across unobserved single-stain source-draw BSCCM cells (avoiding `N143` noisy `reg` distillation and `K049` diversity collapse).

## Changes
- Implemented `--dump-train-preds 1` (saving `L` logits & `G` indices) and `--lin-pseudo` / `--lin-pseudo-w` / `--lin-pseudo-tau` KL distillation in `scripts/train_lf.py`; unit-tested cleanly (`tests/test_n168_n170_modules.py`, 13 passed).
- Dumped frozen source-draw ViT `L_lin` logits (`BSCCM_n169_dump_sbl_cc.cmds` SLURM `16022565` `00:09:28`, `BSCCM_n169_dump_dbl_cc.cmds` SLURM `16022566` `00:07:39`, exit `0:0`) across all 8 `n161_s2_sbl_lymph` & `n163_s2_dbl_lymph` Stage-2 checkpoints (strictly zero test-draw data) and trained `n169_s2_cnxb_s{0,1}_{b10,b01}` (SLURM `16022675`, `00:16:56`, exit `0:0`, zero tracebacks) with `N168` stack + `--lin-pseudo-w 0.35 --lin-pseudo-tau 2.0`.

## Evidence
- **Standalone `n169_s2_cnxb_ens2 [lin]` (`BSCCM_n168_n170_scores.csv`, `BSCCM_n168_n170_bootstrap.csv`):**
  - Seeds: `s0 min8 = 0.4408`, `s1 min8 = 0.4346`; 2-seed ensemble achieves `min8 = 0.4447`, **highest single-model `mean8 = 0.6760`** (`+0.0031 CI [+0.0001, +0.0060] p=0.9765` vs `N159 0.6728`), `GOAL = 0.7026`, `HLA-DR = 0.4981`, `CD56 = 0.5347`, `CD123 = 0.6142`, **lowest single-model `slide_ctrl = 0.0291`** (`N159 0.0330`, `N168 0.0337`), `macro_prauc = 0.7029` / `0.7702` clean, `clean_bal = 0.7091`, `clean_rec_B = 65.4%`.
  - misses pre-registered `clean_bal > 0.712` / `bal3 > 0.735`: `bal = 0.6690`, `bal3 = 0.7250` (`-0.0118 p=0.0930` vs `N168 0.7370`), `rec_NK = 69.9%` / `72.0%` clean (`-0.0292 p=0.0655` vs `N168`).
- **Ensemble contributions:** lifts `N159+N165+N168+N169 (Conv4)` to **`min8 = 0.4474`** (`clean_macro_prauc = 0.7707`), and `N169 + SBL2` reaches `HLA-DR = 0.5070`, `bal3 = 0.7431`, `GOAL = 0.7072`.
- Plot: `.agent-research/plots/min8_2026-12-18_2019.png`.

## Outcome
**KILL standalone (misses pre-registered `clean_bal > 0.712` / `bal3 > 0.735` Keep thresholds and trails `N168` on `bal3` / `NK` recall; FLAT on `min8` GOAL `0.4447 < 0.4478`); KEEP in ensemble:** sets lowest `slide_ctrl = 0.0291`, top single-model `mean8 = 0.6760` (`p=0.9765`) and `macro_prauc = 0.7702` clean, pushing `Conv4` to `min8 = 0.4474`.

## Outputs
- `.agent-research/results/N169-cross-family-vit-large-lineage-logit-dis/BSCCM_n169_{dump_sbl,dump_dbl,s2_cnxb}_cc.cmds`
- `.agent-research/results/N169-cross-family-vit-large-lineage-logit-dis/BSCCM_n169_plot.csv`
- `.agent-research/plots/min8_2026-12-18_2019.png`
- `/p/scratch/hai_1421/bsccm/runs/n169_s2_cnxb_s{0,1}_{b10,b01}`

## Next
