# N159 · Marker-selective FOV gating, cosine-weight head, hard-negative ranking, and Healthy Cleanet 5-lineage ConvNeXt-B

type: exp · date: 2026-12-15 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N159 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N159 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N159-slug/ + external absolute paths -->

## Next
