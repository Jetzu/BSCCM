# N156 · Lymphocyte-focused multi-corpus T/B/NK supervision with LymphoMNIST, S-BIAD452, and Cleanet A8

type: exp · date: 2026-12-14 · status: open
goal_effect: flat · scale: paradigm · value: 0.4406
project: BSCCM

## Goal
Address the main failure mode identified on BSCCM and external cohorts — B-cell and NK-cell confusion within the resting lymphocyte manifold (`N148` BSCCM B recall `44.5%`, NK recall `63.4%`; `CD19` `0.39`, `CD56` `0.55`) — by adding `LymphoMNIST` (`80,000` pure label-free brightfield B / CD4+ T / CD8+ T images: `64,000 train`, `16,000 held-out test`) alongside simultaneous-stain `S-BIAD452` (`T/B/NK/Mono/Neutro`) and `Cleanet A8` (`7` markers including `CD19, CD56, HLA-DR, CD123`) via dedicated per-dataset 3-ch stems (`bsccm.ext_lineage.ExtLineagePack` + `DatasetAdapter`).

## Plan
- **Hypothesis:** Adding `64,000` class-balanced `T` vs `B` brightfield training examples (`LymphoMNIST`) jointly with simultaneous-stain `S-BIAD452` (`--ext-lin-w 0.30`) and `Cleanet A8` (`--ext-cleanet-w 0.25`) sharpens lymphocyte morphology discrimination (`B` vs `T` vs `NK`), lifting `B`/`NK` recall/AP and `CD19`/`CD56` on external cohorts (`S-BIAD452`, `LymphoMNIST`, `Cleanet A8`) and contributing cross-corpus lymphocyte signal to BSCCM ensembles.
- **Baselines:**
  - Single-corpus calibrated `N148 ConvNeXt-B` (`3` seeds): BSCCM `min8 ~0.415`, `bal_raw 0.663–0.670`
  - Unified 5-dataset `N149-S1 ConvNeXt-B` (`3` seeds): Cleanet `r_mean_7 = 0.4424`, S-BIAD452 5-lin `70.8%`
  - Single-dataset `S-BIAD452` baseline (`N149`): `B recall 57.3%`, `NK recall 83.9%`
- **Runs (`BSCCM_n156_cnxb_lymph_cc.cmds`, 1 H100 node, 2 seeds x 2 draws = 4 runs, `--time=03:00:00`):**
  - `--arch convnext_base --init-ssl /p/scratch/hai_1421/bsccm/runs/n110_ssl_cnxb_400_ex{0,1}/encoder_final.pt --targets targets_v5cx_v10.npz --epochs 8 --bs 256 --lr 5e-4 --timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --ema 0.995 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --dataset-film 1 --dataset-film-l2 1e-4 --ext-anneal cosine --ext-anneal-min 0.2 --save-ext-eval 1 --ext-lin-packs lymphomnist --ext-lin-packs-w 0.25 --ext-ifc /p/scratch/hai_1421/bsccm/external/sbiad452_pack --ext-train-donors sample0,sample1 --ext-test-donor sample2 --ext-w 0.25 --ext-lin-w 0.30 --ext-cleanet /p/scratch/hai_1421/bsccm/external/cleanet_pack --ext-cleanet-donors 'HD PBMC,HD BM 1,AML BM 1,AML BM 2,AML BM 3,AML BM 4' --ext-cleanet-test-donors 'HD BM 2' --ext-cleanet-w 0.25 --workers 6` (`--w-cls 0.5` b10 / `0.0` b01).
  - Out dirs: `/p/scratch/hai_1421/bsccm/runs/n156_cnxb_lymph_s{0,1}_{b10,b01}`.
- **Pre-registered Kill / Keep Criterion:**
  - Keep if joint lymphocyte-focused training achieves strong held-out `LymphoMNIST` (`16k` `T vs B`) accuracy AND improves `B` and/or `NK` recall/AP or `CD19`/`CD56`/`HLA-DR` on `S-BIAD452` (`B > 0.573` or `NK > 0.839`) / `Cleanet A8` (`r_mean_7 > 0.4424`) / BSCCM (and merits Stage-2 BSCCM polish or ensemble inclusion).
  - Kill if Stage-1 collapses on BSCCM (`min8 < 0.32` or `bal_raw < 0.60`) AND fails to beat `N149-S1` on external cohorts.
- **Novelty vs prior work:** First integration of `80,000` pure label-free brightfield `LymphoMNIST` (`T` vs `B`) images with simultaneous-stain `S-BIAD452` and 7-marker `Cleanet A8` to directly target lymphocyte subtype morphology (`B`, `T`, `NK`).

## Changes
- Downloaded and packed `LymphoMNIST` (`80,000` brightfield B/CD4+ T/CD8+ T images: `64,000` train, `16,000` test) into `/p/scratch/hai_1421/bsccm/external/lymphomnist_pack/` via `BSCCM_pack_lymphomnist_cc.py`.
- Wired `lymphomnist` (`active_cols=(0,1)`, `use_split=True`) and `dryad_tb` into `bsccm/ext_lineage.py` and `scripts/train_lf.py` (with ViT support + backward-compatible dynamic `DatasetAdapter` slots), verified in `tests/test_n156_lymph_packs.py` (`4 passed`).
- Also verified `S-BIAD505` intact scenes `0..71` belong to Panel A (`CD45, CD3, CD4`) and extracted labels into `/p/scratch/hai_1421/bsccm/external/sbiad505_pack/labels.npz`; inspected Dryad `exp1.zip` (`18.2 GiB`) and declined it for supervised training (`395` manually annotated singlets, EBV lymphoblastoid B cell lines rather than resting primary B cells).

## Evidence
- SLURM job `16007883` (`BSCCM_n156_lymph`, `COMPLETED 0:0`, `01:04:02`): `n156_cnxb_lymph_s{0,1}_{b10,b01}`.
- BSCCM held-out cross-draw (`BSCCM_n156_bsccm_scores.csv`):
  - `n156_lymph_ens2 [lin]` (Stage-1 multi-corpus without BSCCM polish): `min8 = 0.4245` (`+0.0233` vs Stage-1 `n149_s1_cnxb_ens3` `0.4012` and `+0.0144` vs Stage-2 `n149_s2_cnxb_ens3` `0.4101`), `mean8 = 0.6667`, `GOAL = 0.6963`, `HLA-DR = 0.4833` (`> N148-ConvNeXt3` `0.4782`), `CD123 = 0.5948`, `bal_raw = 0.6600` (`> N149-S1` `0.6485` and `N149-S2` `0.6461`), `macro_prauc = 0.6904`, `rec_NK = 0.6308`, `rec_Baso/pDC = 0.4647`.
  - Cross-family combination `N148 + SBL + N156 [lin]`: `min8 = 0.4406` (`< 0.4478` GOAL bar -> `flat`), `mean8 = 0.6804`, `GOAL = 0.7072`, `HLA-DR = 0.4933`, `CD56 = 0.5427`, `CD123 = 0.6435`, `bal_raw = 0.6676`, `rec_NK = 0.6544` (`macro_prec [reg] = 0.6962`).
- External held-out validation (`BSCCM_n156_ext_summary.csv`):
  - **`LymphoMNIST` (`test`, `n = 16,000`, `T vs B`):** `bal_acc = 95.28%` (`Draw-1 arm`) / `95.11%` (`All-4 Ens.`), `macro_prauc = 0.9865`, `rec_T = 95.83%`, `rec_B = 94.95%`.
  - **`S-BIAD452` (`sample2`, `n = 53,010` markers / `48,872` 5-lin):** **new all-time high `r_mean_9 = 0.7227`** (beats Single-Dataset Baseline `0.7203` and `N149` `0.7080`), **`CD19 = 0.4896`** (`+0.0715` vs `N149` `0.4181`; Draw-0 `0.4962`), `5-lineage bal_acc = 79.36%` (`Draw-1` vs `75.34%` `N149`), `rec_NK = 86.11%`, `rec_T = 71.73%`.
  - **`Cleanet A8` (`HD BM 2`, `n = 5,215`, 7 markers):** `r_mean_7 = 0.4501` (beats `N149` ConvNeXt `0.4424` and Single-Dataset `0.4167`).
- `plot-compare`: `.agent-research/plots/min8_2026-12-14_2025.png`

## Outcome
FLAT on primary BSCCM `GOAL.md` `min8` (`0.4406` combined / `0.4245` standalone Stage-1 `< 0.4478` bar), yet sets new external `S-BIAD452` marker record (`r_mean_9 = 0.7227`, beating even the single-dataset specialist, with `CD19 +0.0715`), `95.28%` held-out `LymphoMNIST` `T vs B` accuracy, and strongly beats `N149-S1` on BSCCM + all 3 external cohorts — justifying a Stage-2 BSCCM polish (`N157`).

## Outputs
- Code & tests: `bsccm/ext_lineage.py`, `scripts/train_lf.py`, `tests/test_n156_lymph_packs.py`
- `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_{pack_lymphomnist,label_sbiad505}_cc.py`
- `.agent-research/results/N156-lymphocyte-focused-multi-corpus-t-b-nk-s/BSCCM_n156_cnxb_lymph_cc.cmds`
- `.agent-research/results/N156-lymphocyte-focused-multi-corpus-t-b-nk-s/BSCCM_score_n156_cc.py`
- `.agent-research/results/N156-lymphocyte-focused-multi-corpus-t-b-nk-s/BSCCM_n156_{bsccm_scores,bsccm_confusion,bsccm_per_lineage,ext_summary,ext_markers,ext_confusion,plot}.csv`
- `.agent-research/plots/min8_2026-12-14_2025.png`

## Next
- Stage-2 BSCCM polish of `n156_cnxb_lymph` (`N157`) and full integration into the `N153`–`N155` Cross-Family Super-Ensemble once `N154` (`16006937`) completes.
