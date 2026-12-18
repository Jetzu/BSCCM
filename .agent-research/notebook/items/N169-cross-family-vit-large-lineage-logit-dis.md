# N169 · Cross-family ViT-Large lineage logit distillation onto unmeasured source-draw BSCCM cells (ConvNeXt-B)

type: exp · date: 2026-12-18 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N169 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N169 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N169-slug/ + external absolute paths -->

## Next
