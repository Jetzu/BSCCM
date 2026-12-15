# N161 · Multi-corpus lymphocyte-focused SuperBloom-L with consensus gates, cosine head, and Healthy Cleanet 5-lineage supervision

type: exp · date: 2026-12-15 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Equip the 304M-parameter hematology ViT-Large backbone (`SuperBloom-L`, `224px`, ViT-safe `--led-drop 0.0`) with `N159`'s complete lymphocyte-focused multi-corpus training stack (`LymphoMNIST` + `S-BIAD452` + Healthy `Cleanet A8` 5-lineage CE + marker-selective consensus gates + uncapped cosine `lin` head + hard-negative ranking + FOV-mean `autofl` decorrelation), followed by 5-epoch Stage-2 BSCCM equivariant polish, to lift ViT-family `T/B/NK` classification and strengthen the strictly inductive `CrossFam` Super-Ensemble.

## Plan
- **Hypothesis:** In `N153`/`CrossFam`, `SuperBloom-L` already contributed `~0.91` residual diversity against `ConvNeXt-B` and strong `T vs B` (`0.97`+) / `NK` cues despite never being trained with `LymphoMNIST`, Cleanet 5-lineage CE, or calibrated FOV-clean cosine lineage heads. Adding the `N159` multi-corpus lymphocyte stack onto `SuperBloom-L` (then polishing on BSCCM) will turn the ViT-Large family into a much stronger lymphocyte classifier and lift both alignment (`min8`, `mean8`) and `T/B/NK` fusion.
- **Baselines (`N151 SBL-224`, `N153 S2-MC-SBL`, `CrossFam-Clean50`):**
  - `n151_sbl_ens2 [lin]`: `min8 = 0.4127`, `mean8 = 0.6560`, `bal_raw = 0.6482`.
  - `n153_s2_sbl_ens2 [lin]`: `min8 = 0.3692`, `mean8 = 0.6596`, `CD123 = 0.6207`, `bal_raw = 0.6377`, `macro_prauc = 0.6595`.
  - `CrossFam-Clean50 [src-reg+lin]`: `min8 = 0.4353`, `mean8 = 0.6804`, `bal_raw = 0.6687`, `macro_prauc = 0.6965`.
- **Runs (`BSCCM_n161_s1_sbl_cc.cmds` & `BSCCM_n161_s2_sbl_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n161_s1_sbl_lymph_s{0,1}_{b10,b01}`): `superbloom_l`, `10` ep, `--bs 128 --lr 3.5e-4 --enc-lr-mult 0.1 --drop-path 0.2 --led-drop 0.0 --grad-ckpt 1 --ext-cleanet ... --ext-cleanet-donors "HD PBMC,HD BM 1,HD BM 2" --ext-cleanet-w 0.5 --ext-cleanet-lin-w 0.5 --ext-ifc ... --ext-w 0.5 --ext-lin-w 0.5 --ext-lin-packs lymphomnist --ext-lin-packs-w 0.5 --dataset-film 1 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --save-ext-eval 1`.
  - Stage-2 (`n161_s2_sbl_lymph_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--init-trunk-from` Stage-1 `ckpt.pt`, `--lr 1e-4 --enc-lr-mult 0.25 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --grad-ckpt 1 ...`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 beats `N153 S2-MC-SBL` (`bal_raw > 0.6377`, `macro_prauc > 0.6595`, `min8 > 0.3692`) AND improves `N151 SBL-224` on `bal_raw` / `macro_prauc` (`> 0.650` / `> 0.675`) or lifts `CrossFam` Super-Ensemble above `CrossFam-Clean50` (`bal_raw > 0.6687`, `macro_prauc > 0.6965`, `min8 > 0.4353`).
  - Kill if Stage-2 falls below `N153` on both `bal_raw` (`< 0.635`) and `mean8` (`< 0.650`), OR collapses `CD123 < 0.50`.
- **Novelty vs prior work:** First joint multi-corpus lymphocyte (`LymphoMNIST + S-BIAD452 + Healthy Cleanet 5-lineage`) supervision of 304M `SuperBloom-L` with marker-selective FOV gating and calibrated cosine lineage optimization.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N161 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N161 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N161-slug/ + external absolute paths -->

## Next
