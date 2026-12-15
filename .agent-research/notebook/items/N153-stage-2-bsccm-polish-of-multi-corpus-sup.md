# N153 · Stage-2 BSCCM polish of Multi-Corpus SuperBloom-L and inductive cross-family ensemble calibration

type: exp · date: 2026-12-14 · status: done
goal_effect: flat · scale: module · value: 0.4353
project: BSCCM

## Goal
1. Complete the 2-stage curriculum (`N149` pattern) for `Multi-Corpus SuperBloom-L` (`N151`): warm-start from `n151_sbl_mc_s{0,1}_{b10,b01}/ckpt.pt` via `--init-trunk-from` and run a BSCCM-only Stage-2 polish with anti-diagonal LED symmetry + cross-slide regularization (`--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`) while keeping `--led-drop 0.0` (ViT-safe rule, `K075`).
2. Integrate the ConvNeXt calibrated/plain family with Hematology ViT-Large (`N151 SuperBloom-L`, `N151 DinoBloom-L`, `N153 Stage-2 MC-SBL`, `N154 HiRes-352 SBL`, and `N155 ConvNeXt-GAR-CoExp`) using **strictly inductive** source-draw-only scaling (`Y[tr]` mean/SD; zero test-draw cell stats, fixing `N152` Red-Team finding).

## Plan
- **Hypothesis:** Stage-1 multi-corpus `SuperBloom-L` (`n151_sbl_mc`) learned strong hematology representations (Cleanet A8 `0.4759` record) but trailed on BSCCM (`min8 0.3415`, `mean8 0.6258`) due to multi-corpus gradient competition and missing BSCCM cross-slide/symmetry regularization. Polishing on BSCCM-only (`5` epochs, `lr=1e-4`, `enc_lr_mult=0.25`, `drop_path=0.15`, `ema=0.998`, `--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`) will recover BSCCM `min8` / `mean8` / 6-lineage accuracy while preserving external-corpus diversity for cross-family ensembling.
- **Baselines:**
  - Stage-1 MC-SBL (`N151`): `min8 = 0.3415`, `mean8 = 0.6258`, `GOAL = 0.6594`, `bal_raw = 0.6199`
  - Standalone 224px `SuperBloom-L` (`N151`): `min8 = 0.4127`, `mean8 = 0.6560`, `GOAL = 0.6832`, `bal_raw = 0.6482`
  - Best ConvNeXt calibrated (`N148-ConvNeXt3`): `min8 = 0.4335`, `mean8 = 0.6753`, `bal_raw = 0.6704`, `macro_prauc = 0.6931`
  - Previous best cross-family ensembles (`N151`): `ConvNeXt3+SBL min8 = 0.4383` / `bal_raw = 0.6668`; `Plain-5+ViTL mean8 = 0.6827` / `GOAL = 0.7090`
- **Runs (`BSCCM_n153_sbl_s2_cc.cmds`, 2 seeds x 2 draws = 4 runs on 1 H100 node):**
  - Init `--init-trunk-from /p/scratch/hai_1421/bsccm/runs/n151_sbl_mc_s{s}_{d}/ckpt.pt`
  - `--arch superbloom_l --targets targets_v5cx_v10.npz --epochs 5 --bs 128 --lr 1e-4 --enc-lr-mult 0.25 --drop-path 0.15 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --ema 0.998 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --dataset-film 1 --dataset-film-l2 1e-4 --grad-ckpt 1 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
- **Pre-registered Primary & Kill Criterion:**
  - Primary bar (module): clear `N151` `ConvNeXt3+SBL` (`0.4383` + noise `0.0175` -> `0.4558` for `improved` on GOAL; otherwise `flat` on GOAL) OR demonstrate strictly inductive cross-family Super-Ensemble gains (with 2,000-FOV paired bootstrap CI > 0) across `min8`, `mean8`, `GOAL`, and 6-lineage `bal_raw`/`macro_prauc` while improving Stage-2 over Stage-1 `n151_sbl_mc`.
  - Kill if Stage-2 degrades relative to Stage-1 `n151_sbl_mc` (`min8 < 0.3415` or `mean8 < 0.6258`) or collapses `CD123` (`< 0.45`).
- **Novelty vs prior work:** First Stage-2 BSCCM polish of Multi-Corpus `SuperBloom-L` combined with Red-Team-verified strictly inductive source-only (`Y[tr]`) cross-family ensemble calibration.

## Changes
- Executed 4 Stage-2 BSCCM polish runs (`n153_s2_sbl_s{0,1}_{b10,b01}`, SLURM job `16006936`, walltime `01:21:41`, `exit 0:0`) initialized from `n151_sbl_mc_s{s}_{d}/ckpt.pt`.
- Implemented strictly inductive source-draw standardization (`Y[tr]` mean/SD; zero target-draw leakage) and evaluated cross-family combinations (`CrossFam-Calib`, `CrossFam-Full`, `CrossFam-Clean50`, `CrossFam-CleanFull`, and `CrossFam-CleanFull + Cleanet HLADR`) in `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_score_n153_n155_cc.py`.
- Delivered two Nature-style multi-panel figures (`BSCCM_N153_N157_cross_family_alignment` and `BSCCM_N153_N157_cross_family_confusion`) to `/p/home/jusers/gerstung1/jureca/BSCCM_figures/`.

## Evidence
- **Stage-2 vs Stage-1 MC-SBL (`n153_s2_sbl_ens2 [lin]` vs `n151_sbl_mc_ens2 [lin]`):**
  - `min8`: `0.3692` vs `0.3415` (`+0.0278`, 2,000-FOV bootstrap CI `[+0.0063, +0.0533]`, `p=0.995`)
  - `mean8`: `0.6596` vs `0.6466` (`+0.0128`, CI `[+0.0061, +0.0198]`, `p=1.000`); `GOAL 0.6854`
  - `CD123`: `0.6207` vs `0.5496` (`+0.0710`, CI `[+0.0255, +0.1183]`, `p=0.997`)
  - `CD19`: `0.3692` (`+0.0270`, `p=0.996`); `HLA-DR`: `0.4777`; `CD56`: `0.5298`; `bal_raw`: `0.6377` (`macro_prauc 0.6595`); `slide_ctrl`: `0.0336` (down from `0.0370`); `resid_ConvNeXtB`: `0.9228`.
- **Strictly inductive Cross-Family Super-Ensembles:**
  - `CrossFam-Clean50 [src-reg+lin]` (`Conv3+N157 + SBL2`): `min8 0.4353`, `mean8 0.6804`, `GOAL 0.7065`, `bal_raw 0.6687`, `macro_prec 0.6853`, `macro_f1 0.6562`, `macro_prauc 0.6965` (B AP `0.4686`, NK AP `0.4599`, Baso/pDC AP `0.4053`, NK rec `0.6308`). vs `N148-ConvNeXt3`: `HLA-DR +0.0160` (CI `[+0.0081, +0.0240]`, `p=1.000`).
  - `CrossFam-CleanFull [src-reg+lin]`: `min8 0.4293`, `mean8 0.6832`, `GOAL 0.7096`, `CD56 0.5481`, `CD123 0.6558`, `CD14 0.8457`, `CD16 0.9068`, `bal_raw 0.6657`, `macro_prauc 0.6970` (`CrossFam-Full [src-reg+lin] 0.6973`). vs `N148-ConvNeXt3`: `mean8 +0.0082` (CI `[+0.0024, +0.0142]`, `p=0.9995`), `HLA-DR +0.0196` (CI `[+0.0129, +0.0267]`, `p=1.000`).
  - `CrossFam-CleanFull + Cleanet HLADR`: `min8 0.4293`, **`mean8 0.6842`**, **`GOAL 0.7103`**, **`HLADR 0.5056`**, `bal_raw 0.6657`. vs `E14-wcls0`: `min8 +0.0380` (CI `[+0.0110, +0.0676]`, `p=0.9995`), `mean8 +0.0077` (CI `[+0.0031, +0.0128]`, `p=1.000`), `bal_raw +0.0148` (CI `[+0.0010, +0.0305]`, `p=0.9825`).
- Plot compare: `.agent-research/plots/min8_2026-12-15_0710.png` (vs `n151_sbl_lin`).

## Outcome
- Stage-2 BSCCM polish cleanly passes the Stage-2-vs-Stage-1 criterion (`CD123 +0.0710`, `min8 +0.0278`, `mean8 +0.0128`), and strictly inductive source-calibrated cross-family fusion sets new highs on `mean8` (`0.6842`), `GOAL` (`0.7103`), `HLA-DR` (`0.5056`), and `macro_prauc` (`0.6973`), while `min8` remains `flat` relative to `GOAL.md` (`0.4353 < 0.4478`).

## Outputs
- Runs: `/p/scratch/hai_1421/bsccm/runs/n153_s2_sbl_s{0,1}_{b10,b01}`
- Tables: `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_n153_n155_{scores,confusion,per_lineage,diversity,bootstrap,plot}.csv`
- Scripts: `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_score_n153_n155_cc.py`, `BSCCM_make_n153_n157_alignment_fig_cc.py`, `BSCCM_make_n153_n157_cm_fig_cc.py`
- Figures: `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N153_N157_cross_family_alignment/`, `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N153_N157_cross_family_confusion/`
- Plot: `.agent-research/plots/min8_2026-12-15_0710.png`

## Next
- Use `CrossFam-Clean50` (`min8 0.4353`, `bal_raw 0.6687`, `PR-AUC 0.6965`) / `CrossFam-CleanFull + Cleanet HLADR` (`mean8 0.6842`, `GOAL 0.7103`, `HLA-DR 0.5056`) as the strictly inductive portfolio reference; address `REVIEW DUE` before opening new experiments.
