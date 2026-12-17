# N159 · Marker-selective FOV gating, cosine-weight head, hard-negative ranking, and Healthy Cleanet 5-lineage ConvNeXt-B

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: paradigm · value: 0.4426
project: BSCCM

## Goal
Test whether fixing all four `N158`-diagnosed lymphocyte bottlenecks simultaneously — (1) marker-selective FOV gate cleaning (`CD19/CD3/CD123` `ONLY_GLOB` + gray-zone masking, keeping `CD14/CD16` global), (2) uncapped prior calibration (`--lin-pos-w-cap 35.0 --lin-la-tau 1.0`) + L2 weight-normalized `CosineResMLPHead` inside `model['lin']` only (`--lin-cosine-scale 12.0`, leaving `reg` `h` unnormalized), (3) hard-negative weighted within-slide pairwise AUROC (`--lin-hard-neg-tau 0.5`) + FOV-mean `autofl` negative decorrelation (`--lin-af-decorr 0.1` using `af_fov`), and (4) **Healthy Cleanet A8** (`HD PBMC, HD BM 1, HD BM 2`) 5-lineage supervision (`--ext-cleanet-lin-w 0.5`) alongside `LymphoMNIST` + `S-BIAD452` — dramatically improves `T/B/NK` separation and 6-lineage classification without hurting `CD123` or `min8` alignment (`ConvNeXt-B`, Stage-1 -> Stage-2 BSCCM polish).

## Plan
- **Hypothesis:** Removing `28.1%/14.5%` `CD19` FOV-spike neutrophil contamination, fixing the `-3.50/-3.33` `L_NK` calibration bias via `pos_w_cap=35`/`tau_la=1.0`/cosine-weight normalization, focusing pairwise margin gradients on lookalike lymphocytes via `hard_neg_tau=0.5`, breaking FOV-level `autofl` drift on `y_c=0` cells, and supervising Cleanet's 5 healthy lineages will substantially raise `B` & `NK` recall, 3-way `T/B/NK` `bal3`, `bal_raw`, `macro_f1`, and `macro_prauc` on both `global_v10` and `BOTH(g&w)` gates.
- **Baselines (`N157` Stage-2 ConvNeXt & `N148-ConvNeXt3`):**
  - `N157` (`n157_s2_lymph_ens2 [lin]`): `min8 = 0.4400`, `mean8 = 0.6702`, `bal_raw = 0.6624`, `macro_prec = 0.6787` (`[reg] 0.6931`), `macro_prauc = 0.6912`, `b10 B/NK = 61.5% / 50.0%`, `b01 T/B/NK = 67.3% / 20.0% / 75.9%`.
  - `N148-ConvNeXt3 [lin]`: `min8 = 0.4335`, `mean8 = 0.6753`, `bal_raw = 0.6704`, `macro_prauc = 0.6931`.
  - `CrossFam-Clean50 [src-reg+lin]`: `bal_raw = 0.6687`, `macro_f1 = 0.6562`, `macro_prauc = 0.6965`.
- **Runs (`BSCCM_n159_s1_cnxb_cc.cmds` & `BSCCM_n159_s2_cnxb_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n159_s1_cnxb_s{0,1}_{b10,b01}`): `ConvNeXt-B` (`B400` SSL), `10` ep, `--bs 256 --lr 5e-4 --ext-cleanet ... --ext-cleanet-donors "HD PBMC,HD BM 1,HD BM 2" --ext-cleanet-w 0.5 --ext-cleanet-lin-w 0.5 --ext-ifc ... --ext-w 0.5 --ext-lin-w 0.5 --ext-lin-packs lymphomnist --ext-lin-packs-w 0.5 --dataset-film 1 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --save-ext-eval 1` (`--w-cls 0.5` b10 / `0.0` b01).
  - Stage-2 (`n159_s2_cnxb_s{0,1}_{b10,b01}`): `--init-trunk-from` Stage-1 `ckpt.pt`, `5` ep BSCCM equivariant polish (`--drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 beats `N157` / `N148-ConvNeXt3` on 6-lineage classification (`bal_raw > 0.670` OR `macro_prauc > 0.695` OR `3-way T/B/NK bal3 +>= 0.03`) across both `global_v10` and `BOTH(g&w)` gates while maintaining `CD123 >= 0.57` and `min8 >= 0.42`.
  - Kill if `bal_raw < 0.655` and `macro_prauc < 0.680`, OR `CD123 < 0.54`.
- **Novelty vs prior work:** Combines marker-selective consensus FOV gating, FOV-mean (not per-cell) `autofl` decorrelation preserving LGL NK biology, L2-cosine minority stabilization in `lin` only, uncapped prior calibration, hard-negative ranking, and Healthy Cleanet 5-lineage supervision.

## Changes
- Implemented marker-selective consensus FOV gating in `bsccm/lineage.py` (`compute_bsccm_lineage_gates(..., consensus_fov_mask=True)`), `CosineResMLPHead`, hard-negative within-slide pairwise AUROC ranking (`hard_neg_tau=0.5`), FOV-mean `autofl` negative decorrelation (`neg_autofl_decorr_loss`), and `compute_cleanet_lineage_labels` (`Healthy Cleanet A8` 5-lineage supervision).
- Fixed `masked_ext_lineage_ce` in `bsccm/ext_lineage.py` to skip `-1` ambiguous labels and accept `class_weights` (`13/13` unit tests passed in `tests/test_n159_lymph_modules.py`).

## Evidence
- **SLURM runs:** Stage-1 `16010425` (`01:04:59`) -> Stage-2 `16010760` (`00:16:47`), `/p/scratch/hai_1421/bsccm/runs/n159_s{1,2}_cnxb_s{0,1}_{b10,b01}` (Stage-1 external held-out: `S-BIAD452 r9 = 0.6967`, `5-lin = 76.26%`, `Cleanet r7 = 0.4205`, `Cleanet 5-lin = 40.53%`, `LymphoMNIST = 93.46%`).
- **Stage-2 per-seed & 2-seed ensemble vs `N157` (`BSCCM_n159_n164_scores.csv`, `BSCCM_n159_plot.csv`):**
  - `s0`: `min8 = 0.4394`, `mean8 = 0.6679`, `bal = 0.6601`, `clean_bal = 0.6957`; `s1`: `min8 = 0.4298`, `mean8 = 0.6707`, `bal = 0.6706`, `clean_bal = 0.7114`.
  - **2-seed `n159_s2_cnxb_ens2`:** **new single-arch record `min8 = 0.4426`** (`> N157 0.4400`), `mean8 = 0.6728`, `GOAL = 0.7004`, `CD123 = 0.6076`, `bal = 0.6680`, `macro_f1 = 0.6618`, `macro_prauc = 0.6969`, `bal3 = 0.7301` (`CLEAN bal = 0.7057`, `CLEAN bal3 = 0.7276`, `CLEAN T/B/NK = 70.7 / 63.5 / 73.1%`), `slide_ctrl = 0.0330`.
  - **vs `N157 S2` (2,000-FOV bootstrap):** `NK rec +0.0960` `[+.0226, +.1739]`, `p = 0.9960`.
  - **Best cross-family classifier (`N159 + N151/N153 SBL2`, 50/50):** `bal = 0.6865`, `macro_f1 = 0.6792`, `macro_prauc = 0.7002` (`0.7665` clean), `bal3 = 0.7471` (`CLEAN bal = 0.7252`, `CLEAN bal3 = 0.7474`, `T/B/NK = 73.8 / 65.4 / 72.4%`, `B -> Neutro` `19.0% -> 3.8%` on clean gates); vs `CrossFam-Clean50`: `NK +0.0872` `[+.0433, +.1432]` (`p = 1.0000`), `bal3_clean +0.0620` `[+.0132, +.1349]` (`p = 0.9985`).
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1209.png)

## Outcome
**KEEP (landmark lymphocyte & alignment advance; FLAT on strict `0.4478` `min8` GOAL bar):** New single-architecture `min8 = 0.4426` and transforms `NK` (`+9.6 pp`) and `B` (`63.5%` clean) recall without raising slide leakage (`slide_ctrl 0.0330`). Diagnosed remaining bottleneck: stacking `pos_w_cap=35` with `la_tau=1.0` shifts `b01` `L_NK` positive (`~20% T -> NK`) and `pair_T_NK` stays `0.8718` -> addressed in `N164`/`N165`.

## Outputs
- [BSCCM_n159_n164_scores.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N159-marker-selective-fov-gating-cosine-weigh/BSCCM_n159_n164_scores.csv)
- [BSCCM_n159_n164_confusion.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N159-marker-selective-fov-gating-cosine-weigh/BSCCM_n159_n164_confusion.csv)
- [BSCCM_n159_n164_bootstrap.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N159-marker-selective-fov-gating-cosine-weigh/BSCCM_n159_n164_bootstrap.csv)
- [BSCCM_n159_n164_external.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N159-marker-selective-fov-gating-cosine-weigh/BSCCM_n159_n164_external.csv)
- [BSCCM_best_lymphocyte_confusion_paper.png](file:///p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_best_lymphocyte_confusion/BSCCM_best_lymphocyte_confusion_paper.png)
- `.agent-research/plots/min8_2026-12-17_1209.png`

## Next
