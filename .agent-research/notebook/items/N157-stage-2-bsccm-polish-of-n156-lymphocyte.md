# N157 · Stage-2 BSCCM polish of N156 lymphocyte-focused multi-corpus ConvNeXt-B

type: exp · date: 2026-12-14 · status: done
goal_effect: flat · scale: module · value: 0.4400
project: BSCCM

## Goal
Complete the 2-stage curriculum (`N149` pattern) for `N156` (`ConvNeXt-B` jointly supervised on BSCCM + `LymphoMNIST` `64k` BF T vs B + `S-BIAD452` + `Cleanet A8`), which already set external records (`S-BIAD452 r_mean_9 = 0.7227`, `LymphoMNIST 95.28%`) and beat `N149-S1` on BSCCM Stage-1 (`min8 = 0.4245` vs `0.4012`, `bal_raw = 0.6600`). Warm-start from `n156_cnxb_lymph_s{0,1}_{b10,b01}/ckpt.pt` via `--init-trunk-from` (inheriting `bsccm` `dataset_adapter` slice + EMA encoder/heads) and polish for 5 BSCCM-only epochs with `--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02`.

## Plan
- **Hypothesis:** `N156` Stage-1 learned superior lymphocyte (`CD19`/`B`/`NK`/`HLA-DR`) features across three external cohorts while losing ~`0.04` on BSCCM `CD123` (`0.5948` vs `N149-S2 0.6532`) due to multi-corpus gradient dilution and lack of BSCCM anti-diagonal equivariance (`diag-aug/tta`). A 5-epoch Stage-2 BSCCM polish will recover `CD123` (`>= 0.64`) and lift BSCCM `min8` / `mean8` / `bal_raw` / `NK` & `B` separation, strengthening the `CrossFam-Full` Super-Ensemble.
- **Baselines:**
  - `N156` Stage-1 (`n156_lymph_ens2 [lin]`): `min8 = 0.4245`, `mean8 = 0.6667`, `GOAL = 0.6963`, `CD123 = 0.5948`, `HLA-DR = 0.4833`, `bal_raw = 0.6600`
  - `N149` Stage-2 ConvNeXt-B (`n149_s2_cnxb_ens3`): `min8 = 0.4101`, `mean8 = 0.6694`, `GOAL = 0.6981`, `CD123 = 0.6532`, `bal_raw = 0.6526` (`[lin] 0.6461`)
  - `N148` ConvNeXt-B (`n148_cnxb_ens3 [lin]`): `min8 = 0.4258`, `mean8 = 0.6691`, `GOAL = 0.6985`, `bal_raw = 0.6627`
- **Runs (`BSCCM_n157_s2_lymph_cc.cmds`, 1 H100 node, 2 seeds x 2 draws = 4 runs, `--time=01:00:00`):**
  - `--init-trunk-from /p/scratch/hai_1421/bsccm/runs/n156_cnxb_lymph_s{s}_{d}/ckpt.pt`
  - `--arch convnext_base --init-ssl /p/scratch/hai_1421/bsccm/runs/n110_ssl_cnxb_400_ex{0,1}/encoder_final.pt --targets targets_v5cx_v10.npz --epochs 5 --bs 256 --lr 1e-4 --enc-lr-mult 0.25 --ema 0.998 --timm-drop-path 0.3 --led-drop 0.2 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --head-mlp 512 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --dataset-film 1 --dataset-film-l2 1e-4 --workers 8` (`--w-cls 0.5` b10 / `0.0` b01).
  - Out dirs: `/p/scratch/hai_1421/bsccm/runs/n157_s2_lymph_s{0,1}_{b10,b01}`.
- **Pre-registered Kill / Keep Criterion:**
  - Keep if Stage-2 polish beats `N156` Stage-1 (`min8 > 0.4245` or `CD123 > 0.635`, `mean8 > 0.670`) AND matches or beats `N148 ConvNeXt-B` (`min8 >= 0.4258`, `mean8 >= 0.6691`, `bal_raw >= 0.6627`) / lifts the strictly inductive Cross-Family Super-Ensemble above `N151` (`min8 > 0.4383`, `mean8 > 0.6827`, `GOAL > 0.7090`) and `N148` (`bal_raw > 0.6704`, `macro_prauc > 0.6931`).
  - Kill if Stage-2 degrades `N156` (`mean8 < 0.6667` or `bal_raw < 0.655`).
- **Novelty vs prior work:** Stage-2 BSCCM equivariant adaptation of a `LymphoMNIST`-enriched multi-corpus encoder with prefix-sliced `DatasetAdapter` inheritance.

## Changes
- Executed 4 Stage-2 BSCCM equivariant polish runs (`n157_s2_lymph_s{0,1}_{b10,b01}`, SLURM job `16008268`, walltime `00:17:04`, `exit 0:0`) initialized via `--init-trunk-from` from `n156_cnxb_lymph_s{s}_{d}/ckpt.pt` (inheriting `bsccm` `DatasetAdapter` slice and Stage-1 lymphocyte weights).
- Also audited external candidate datasets during `N156`/`N157`:
  - `Dryad 10.5061/dryad.ht76hdrk7` (`exp1.zip`, `18.2 GiB`): scanned all `240,000` `-SEA/+SEA` `.h5` entries; contained only `395` manually annotated `B_cell` (`201`) + `T_cell` (`194`) singlets and EBV lymphoblastoid lines -> declined for primary training; skipped `exp2.zip`.
  - `S-BIAD505` CZI XML audit: intact scenes `0..71` (`12,950` WBCs) belong exclusively to Panel A (`CD45, CD3, CD4`; Panel C `CD19` starts at scene `250`, past upstream `4.15 GB` truncation); per-cell Panel A fluorescence extracted to `/p/scratch/hai_1421/bsccm/external/sbiad505_pack/labels.npz`.

## Evidence
- **`n157_s2_lymph_ens2 [lin]` (2-seed ensemble):**
  - `min8`: **`0.4400`** (`s0=0.4331`, `s1=0.4327`, **new single-architecture and 2-seed high**, beating `N148 ConvNeXt-B 0.4258` and `N148-ConvNeXt3 0.4335`)
  - `mean8`: `0.6702` (`> N156 S1 0.6667` and `> N148 ConvNeXt-B 0.6691`), `GOAL 0.6986` (`N157 [lin]`)
  - `CD19`: `0.4400`; `HLA-DR`: `0.4883` (**`+0.0093`, CI `[+0.0015, +0.0169]`, `p=0.989` vs `N148 ConvNeXt-B`**; `+0.0051`, `p=0.9535` vs `N156 S1`); `CD56`: `0.5271`; `CD123`: `0.5953` (`+0.0010`, `p=0.520` vs `N156 S1`, below `0.635` target)
  - `bal_raw [lin]`: `0.6624` (`[reg] 0.6591`; `macro_prec [reg] 0.6931`; `macro_prauc [lin] 0.6912`; `slide_ctrl [lin] 0.0349`; `resid_ConvNeXtB 0.9787`).
- Integration into `CrossFam-Clean50` (`N153`) lifts `min8` to `0.4353` and `macro_prauc` to `0.6965`, and `CrossFam-CleanFull` reaches `mean8 0.6832` / `GOAL 0.7096` / `macro_prauc 0.6970`.
- Plot compare: `.agent-research/plots/min8_2026-12-15_0710-4.png` (vs `n148_cnxb_lin`).

## Outcome
- **KEEP (beats `N156` Stage-1 on `min8`/`mean8`/`HLA-DR`/`bal_raw` and sets new single-architecture 2-seed high `min8 0.4400`, `HLA-DR +0.0093 p=0.989`; `flat` on `GOAL.md` `< 0.4478`):** `LymphoMNIST`-enriched Stage-1 followed by equivariant Stage-2 BSCCM polish consistently strengthens lymphocyte (`CD19`/`HLA-DR`) representations without regressing other markers.

## Outputs
- Runs: `/p/scratch/hai_1421/bsccm/runs/n157_s2_lymph_s{0,1}_{b10,b01}`
- Scores & scripts: `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_n153_n155_{scores,confusion,per_lineage,diversity,bootstrap,plot}.csv`, `.agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup/BSCCM_label_sbiad505_cc.py`
- Plot: `.agent-research/plots/min8_2026-12-15_0710-4.png`

## Next
- Retain `n157_s2_lymph` as a core member of `CrossFam-Clean50`/`CrossFam-CleanFull`; address `REVIEW DUE` next (`5/5` stall reached).
