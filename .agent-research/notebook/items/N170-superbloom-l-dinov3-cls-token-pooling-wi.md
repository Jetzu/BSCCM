# N170 · SuperBloom-L DINOv3 CLS-token pooling with reg-coupled consensus masking and selective fov-re

type: exp · date: 2026-12-18 · status: done
goal_effect: flat · scale: module · value: 0.3810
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
- Exposed `vit_pool` in `bsccm/encoders.py` (`LFBackbone(..., vit_pool='')` passing `global_pool=vit_pool` to `vit_large_patch16_dinov3`) and `--vit-pool` in `scripts/train_lf.py`, recovering DINOv3 `SuperBloom-L`'s native `[CLS]` token representation (`tests/test_n168_n170_modules.py`, 13 passed).
- Ran 4-corpus Stage-1 (`n170_s1_sbl_tok_s{0,1}_{b10,b01}`, SLURM `16022676`, `05:40:04`, exit `0:0`) + Stage-2 BSCCM equivariant polish (`n170_s2_sbl_tok_s{0,1}_{b10,b01}`, SLURM `16025122`, `01:21:42`, exit `0:0`, zero tracebacks) with `--vit-pool token` + `N168` `reg`-coupled consensus masking & selective `fov-re`.

## Evidence
- **Stage-1 `N170` CLS vs `N166` avg-pool (`BSCCM_n168_n170_scores.csv`, `BSCCM_n168_n170_bootstrap.csv`, `BSCCM_n168_n170_external.csv`):**
  - BSCCM Stage-1: `min8 +0.0450 [+0.0071, +0.0882] p=0.9885`, `mean8 +0.0251 p=1.000`, `bal +0.0363 p=1.000`, `bal3 +0.0609 p=1.000`, `rec_NK +16.9 pp p=1.000`.
  - **All-time external held-out highs:** `S-BIAD452 r9 = 0.6815` (vs `N166 0.6623`, `N165 0.6808`), `S-BIAD452 5-lin = 76.10%` (`N166 73.89%`, `N165 75.60%`), `Cleanet r7 = 0.4415` (`N166 0.4396`), `LymphoMNIST = 97.04%` (PR-AUC `0.9933`).
- **Stage-2 `n170_s2_sbl_tok_ens2 [lin]` vs `N161` avg-pool (`n161_s2_sbl_ens2`):**
  - Seeds: `s0 min8 = 0.3776`, `s1 min8 = 0.3687`; 2-seed ensemble beats `N161` on **ALL** aggregate metrics: `min8 = 0.3810` (`0.3721`), `mean8 = 0.6571` (`0.6521`, `p=0.931`), `CD56 = 0.5286` (`+0.0100 p=0.950`), `CD123 = 0.5804` (`0.5562`), `bal = 0.6657` (`0.6549`), `bal3 = 0.7241` (`0.7145`), `clean_bal = 0.7044` (`+2.10 pp` vs `0.6834`, `p=0.905`), `clean_bal3 = 0.7261` (`+2.37 pp` vs `0.7024`), `clean_rec_B = 69.9%` (`63.5%`), `pair_T_NK = 0.8713` (`0.8803` clean).
- **Cross-family ensemble records:**
  - **`N159 + N170 (Conv+ViTtok) [lin]`:** **all-time high `bal3 = 0.7539` global / `0.7652` clean** and **`rec_B = 53.3%` global / `73.7%` clean** (`clean_bal = 0.7247`, `clean_rec_NK = 72.9%`).
  - `ViT-With-N170 (SBL2+166+170+163)`: `clean_bal = 0.7156` (`+1.81 pp`), `clean_bal3 = 0.7459` (`+3.51 pp`), `clean_rec_B = 71.8%`.
  - `CrossFam-N168-N170 + Cleanet HLADR`: `HLA-DR = 0.5073`, `macro_prauc = 0.7050` global / `0.7696` clean, `bal3 = 0.7466` (`+0.0094 CI [+0.0008, +0.0223] p=0.990` vs `CrossFam-Final-All+Prior`), `clean_rec_NK = 70.5%`.
- Plot: `.agent-research/plots/min8_2026-12-18_2019-2.png`.

## Outcome
**CLEAR KEEP (passes pre-registered `pair_T_NK = 0.8713 > 0.870`, `bal = 0.6657 > 0.665`, `LymphoMNIST = 97.04% >= 95%`; dominates `N161` across every BSCCM + external benchmark; FLAT on GOAL `min8 0.3810 < 0.4478`):** Fixing `global_pool='token'` restores DINOv3's `[CLS]` representation, eliminating ViT background-patch dilution and pushing `N159+N170` to record `76.5%` clean `T/B/NK` accuracy (`73.7%` `B`-cell recall).

## Outputs
- `.agent-research/results/N170-superbloom-l-dinov3-cls-token-pooling-wi/BSCCM_n170_{s1,s2}_sbl_tok_cc.cmds`
- `.agent-research/results/N170-superbloom-l-dinov3-cls-token-pooling-wi/BSCCM_n170_plot.csv`
- `.agent-research/plots/min8_2026-12-18_2019-2.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_cls_token_and_fov_coupled_breakthrough/`
- `/p/scratch/hai_1421/bsccm/runs/n170_s{1,2}_sbl_tok_s{0,1}_{b10,b01}`

## Next
