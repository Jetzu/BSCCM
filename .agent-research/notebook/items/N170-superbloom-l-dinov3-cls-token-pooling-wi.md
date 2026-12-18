# N170 · SuperBloom-L DINOv3 CLS-token pooling with reg-coupled consensus masking and selective fov-re

type: exp · date: 2026-12-18 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Fix `bsccm/encoders.py` omitting `global_pool='token'` on 304M `SuperBloom-L` (`vit_large_patch16_dinov3`, which silently defaulted to spatial `'avg'` pooling over mostly empty background patches instead of DINOv3's pretrained `[CLS]` + register representation), and train Stage-1 (4-corpus) -> Stage-2 BSCCM polish with `N168`'s `reg`-coupled consensus masking (`--reg-mask-only-glob 1`), selective `--fov-re`, and `--lin-reg-auc-mult 0.5`.

## Plan
- **Hypothesis (`N167` Assumption Breaker / Synthesis):** Recovering DINOv3's native `[CLS]` token (`--vit-pool token`) on `SuperBloom-L` while masking `ONLY_GLOB` FOV spikes from `reg` and selectively removing `CD19`/`CD56` FOV pedestals (`--fov-re 0.5`) will eliminate `SuperBloom-L`'s `CD19` (`0.3721`) and `CD123` (`0.5562`) deficit relative to `ConvNeXt` and produce an even stronger Cross-Family ViT-Large ensemble member.
- **Baselines (`N161` `SuperBloom-L` `avg` pool `n161_s2_sbl_ens2`):** `min8 = 0.3721`, `mean8 = 0.6521`, `CD123 = 0.5562`, `bal = 0.6549`, `clean_bal = 0.6834`, `bal3 = 0.7145`, `pair_T_NK = 0.8572`.
- **Runs (`BSCCM_n170_s1_sbl_tok_cc.cmds` & `BSCCM_n170_s2_sbl_tok_cc.cmds`, 2 seeds x 2 draws = 4 GPUs on 1 H100 node, ~9–10 GPU-h total):**
  - Stage-1 (`n170_s1_sbl_tok_s{0,1}_{b10,b01}`): `superbloom_l`, `--vit-pool token`, `6` ep on `N161`'s 4 corpora (`BSCCM + S-BIAD452 + Healthy Cleanet + LymphoMNIST`) + `N168` `reg`-coupled flags (`--reg-mask-only-glob 1 --fov-re 0.5 --fov-re-targets single:CD19,single:CD56 --lin-reg-auc-mult 0.5 --save-ext-eval 1`).
  - Stage-2 (`n170_s2_sbl_tok_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--vit-pool token`, `--init-trunk-from` S1 `ckpt.pt`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if `n170_s2_sbl_tok_ens2` beats `N161` on `min8` (`> 0.388`) OR `CD123` (`> 0.585`) OR `pair_T_NK` (`> 0.870`) / `bal` (`> 0.665`), without collapsing `LymphoMNIST` (`>= 95%`).
  - Kill if Stage-2 trails `N161` on `min8` AND `bal`, or degrades `CD123 < 0.52`.
- **Novelty vs prior work:** First activation of DINOv3's native `[CLS]` `token` global pooling on hematology foundation encoder `SuperBloom-L` combined with `reg`-coupled FOV denoising.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N170 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N170 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N170-slug/ + external absolute paths -->

## Next
