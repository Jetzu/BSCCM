# N156 · Lymphocyte-focused multi-corpus T/B/NK supervision with LymphoMNIST, S-BIAD452, and Cleanet A8

type: exp · date: 2026-12-14 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence

## Outcome

## Outputs

## Next
