# N151 · SuperBloom-L and DinoBloom-L hematology ViT-Large for calibrated LF-marker alignment

type: exp · date: 2026-12-14 · status: done
goal_effect: flat · scale: paradigm · value: 0.4383
project: BSCCM

## Goal
Integrate and evaluate 304M hematology-pretrained ViT-Large backbones — **SuperBloom-L** (`dinov3` ViT-L/16) and **DinoBloom-L** (`dinov2` ViT-L/14) — both BSCCM-calibrated and multi-corpus marker-aligned (`BSCCM + S-BIAD452 + Cleanet A8` via native pretrained 3-ch `PatchEmbed`), using ViT-safe regularization (`--led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0 --drop-path 0.1` fixed from `N150` diagnostic) to maximize inductive label-free -> surface marker alignment (`min8`, `mean8`) and 6-lineage classification. Strictly NO virtual staining and NO fluorescence inputs.

## Plan
- **Hypothesis:** Replacing 86M ViT-B/general backbones and eliminating the `N150` `--led-drop 0.2 --fft-mix 0.5 --slide-coral 0.02` collapse bug with 304M hematology-pretrained **SuperBloom-L** and **DinoBloom-L** will recover high-performing ViT-Large alignment (`CD123` + `HLA-DR` + `CD56` + `CD19`), maintain `< 0.90` cross-family residual correlation vs SSL ConvNeXt (`N148`/`N149-S2`), and push both standalone and cross-family alignment + 6-lineage classification beyond current best (`0.4335` best-of-arms / `0.4128` `GOAL.md`).
- **Three Pre-Registered Arms (12 runs across 3 `dc-hwai` 4× H100 nodes in parallel):**
  - **Arm A — `SuperBloom-L` BSCCM-Calibrated** (`n151_sbl_s{0,1}_{b10,b01}`, `BSCCM_n151_sbl_cc.cmds`, 8 epochs, `--time=04:00:00`):
    `--arch superbloom_l --bs 128 --lr 5e-4 --enc-lr-mult 0.1 --drop-path 0.1 --w-cls <0.5 b1to0 | 0.0 b0to1> --targets targets_v5cx_v10.npz --diag-aug 0 --diag-tta 0 --led-drop 0.0 --fft-mix 0.0 --slide-coral 0.0 --ema 0.995 --lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0 --head-mlp 512 --grad-ckpt 1 --workers 8`
  - **Arm B — `DinoBloom-L` BSCCM-Calibrated** (`n151_dbl_s{0,1}_{b10,b01}`, `BSCCM_n151_dbl_cc.cmds`, 8 epochs, `--time=04:00:00`):
    Identical flags with `--arch dinobloom_l`.
  - **Arm C — `SuperBloom-L` Multi-Corpus Marker Alignment** (`n151_sbl_mc_s{0,1}_{b10,b01}`, `BSCCM_n151_sblmc_cc.cmds`, 6 epochs, `--time=05:00:00`):
    Same ViT-safe BSCCM flags + `--grad-ckpt 1 --save-ext-eval 1 --dataset-film 1 --dataset-film-l2 1e-4 --ext-ifc /p/scratch/hai_1421/bsccm/external/sbiad452_pack --ext-train-donors sample0,sample1 --ext-test-donor sample2 --ext-w 0.25 --ext-lin-w 0.25 --ext-cleanet /p/scratch/hai_1421/bsccm/external/cleanet_pack --ext-cleanet-donors 'HD PBMC,HD BM 1,AML BM 1,AML BM 2,AML BM 3,AML BM 4' --ext-cleanet-test-donors 'HD BM 2' --ext-cleanet-w 0.25 --ext-anneal cosine --ext-anneal-min 0.2 --workers 6` (native pretrained 3-ch `PatchEmbed` stems for S-BIAD452 and Cleanet A8).
- **Primary Verdict Rule:** Best cross-family ensemble (`N148 + N149-S2 + N151-SuperBloom-L`) or standalone `N151` arm `min8` vs `GOAL.md` bar (`best + 2 * noise = 0.4478` = `0.4128 + 2 * 0.0175`).
- **Secondary Metrics:** Per-marker `r` across all 8 single markers (`CD19, HLA-DR, CD56, CD123, CD45, CD3, CD14, CD16`), `mean8`, `GOAL`, 6-lineage `bal_raw / macro_prec / macro_prauc`, residual `r` vs `N148` ConvNeXt, and held-out unseen-donor external alignment on `S-BIAD452` (`sample2`, 9 markers + 5-lin) and `Cleanet A8` (`HD BM 2`, 7 markers).
- **Novelty:** First integration and multi-corpus marker-alignment evaluation of 304M `SuperBloom-L` and `DinoBloom-L` hematology foundation ViTs with native pretrained 3-ch external `PatchEmbed` stems and ViT-safe calibration (zero virtual staining).

## Changes

## Evidence
- SLURM jobs (all `dc-hwai`, `exit 0:0`, all 12 runs `eval_preds.npz` + `result.json`):
  - `16004893` (`BSCCM_n151_sbl`, `02:05:27`): `SuperBloom-L` (`n151_sbl_s{0,1}_{b10,b01}`) -> `n151_sbl_ens2 [lin]`: `min8 = 0.4127`, `mean8 = 0.6560`, `GOAL = 0.6832`, `CD19 = 0.4127`, `HLADR = 0.4784`, `CD56 = 0.5275`, `CD123 = 0.5642`, `bal_raw = 0.6482`, `macro_prec = 0.6578`, `macro_prauc = 0.6528`, `resid_N148 = 0.9289` (`vs ConvNeXt-B` `0.9092`).
  - `16004894` (`BSCCM_n151_dbl`, `01:49:27`): `DinoBloom-L` (`n151_dbl_s{0,1}_{b10,b01}`) -> `n151_dbl_ens2 [lin]`: `min8 = 0.3814`, `mean8 = 0.6503`, `GOAL = 0.6781`, `CD19 = 0.3814`, `HLADR = 0.4743`, `CD56 = 0.5201`, `CD123 = 0.5683` (`+0.2928` vs `N150 DinoBloom-B` `0.2755`), `bal_raw = 0.6468`, `Baso/pDC rec = 45.4%`, `resid_N148 = 0.9339` (`vs ConvNeXt-B` `0.9134`).
  - `16004895` (`BSCCM_n151_sblmc`, `04:19:49`): `SuperBloom-L Multi-Corpus` (`n151_sbl_mc_s{0,1}_{b10,b01}`, BSCCM + S-BIAD452 + Cleanet A8) -> `n151_sbl_mc_ens2 [lin]`: `min8 = 0.3415`, `mean8 = 0.6466`, `GOAL = 0.6774`, `CD56 = 0.5324`, `CD45 = 0.7807`, `CD3 = 0.7665`, `bal_raw = 0.6316`, `ap_NK = 0.4470`.
- Cross-family BSCCM ensembles (`BSCCM_n151_scores.csv`):
  - **`ConvNeXt3 + SBL (50/50)`**: **`min8 = 0.4383`** (new all-time `min8`/`CD19` high vs `N148-ConvNeXt3` `0.4335`; `< 0.4478` bar -> primary verdict `flat`), `mean8 = 0.6793`, `GOAL = 0.7056`, `HLADR = 0.4907`, `bal_raw [lin] = 0.6668` (`B rec = 45.8%`, `Baso/pDC rec = 45.4%`).
  - **`Plain-5 + CrossFamily-ViTL`**: `min8 = 0.4337`, **`mean8 = 0.6827`**, **`GOAL = 0.7090`** (new all-time inductive `mean8` & `GOAL` records vs `E14-wcls0` `0.6766`/`0.7070` and `Plain-5` `0.6787`/`0.7061`), `CD56 = 0.5471`, `CD123 = 0.6543`, `macro_prec = 0.6984`.
  - **`N148 + N149-S2 + N151-ViTL2 [lin]`**: `min8 = 0.4290`, `mean8 = 0.6796`, `GOAL = 0.7068`, `CD123 = 0.6533`, `bal_raw = 0.6622`, `macro_prauc = 0.6913`.
- **Held-out external cohorts (`BSCCM_n151_ext_summary.csv`, `BSCCM_n151_ext_markers.csv`):**
  - **Cleanet A8 (`HD BM 2`, `n = 5,215`, 7 markers):** `SuperBloom-L Multi-Corpus (All 4 Ens.)` reaches **`r_mean_7 = 0.4759`** (`+0.0592` over Single-Dataset `ConvNeXt-B` `0.4167`, `+0.0335` over `N149` Unified 5-Dataset ConvNeXt `0.4424`; `CD45 0.6569`, `HLA-DR 0.6325`, `CD14 0.5689`, `CD3 0.5064`).
  - **S-BIAD452 (`sample2`, `n = 53,010`, 9 markers / `n = 48,872`, 5 lineages):** `r_mean_9 = 0.6805` (`CD15 0.9532`, `Siglec8 0.7311`, `CD14 0.8042`, `CD19 0.3176`), 5-lineage balanced accuracy **`76.11%`** (Draw-0 arm `76.58%` > `N149` ConvNeXt `75.34%`).
- `plot-compare`: `.agent-research/plots/min8_2026-12-14_1553.png`

## Outcome
FLAT on primary `GOAL.md` `min8` (`0.4383` cross-family `ConvNeXt3 + SBL (50/50)` and `0.4127` standalone `SuperBloom-L`, both `< 0.4478` statistical bar), while setting new cross-family inductive alignment records across BSCCM (`min8 0.4383`, `mean8 0.6827`, `GOAL 0.7090`) and Cleanet A8 (`0.4759`, `+0.0592` over single-dataset baseline), and confirming that removing blind channel dropout rescues ViT `CD123` (`0.2755 -> 0.5683`).

## Outputs
- Code & tests: `bsccm/encoders.py`, `scripts/train_lf.py`, `tests/test_n151_superbloom.py`
- `.agent-research/results/N151-superbloom-l-and-dinobloom-l-hematology/BSCCM_n151_{sbl,dbl,sblmc}_cc.cmds`
- `.agent-research/results/N151-superbloom-l-and-dinobloom-l-hematology/BSCCM_n151_{scores,confusion,per_lineage,diversity,ext_summary,ext_markers,ext_confusion,plot}.csv`
- `.agent-research/results/N151-superbloom-l-and-dinobloom-l-hematology/BSCCM_{score_n151,make_n151_alignment_fig,make_n151_cm_fig}_cc.py`
- `.agent-research/plots/min8_2026-12-14_1553.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N151_superbloom_alignment/` (fig_no 23)
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N151_superbloom_confusion_matrices/` (fig_no 24)

## Next
- `STALL` reaches `5/5` (`REVIEW DUE`): next session should run autonomous `work-review` (focusing on label-side `CD19`/`CD56` ceiling vs external marker alignment & SSL on `S-BIAD4278` Remoscope 22-donor whole blood).
