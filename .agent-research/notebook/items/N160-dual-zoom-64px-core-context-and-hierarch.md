# N160 · Dual-zoom 64px core-context and hierarchical P(Lymph)*P(T,B,NK/Lymph) multi-corpus ConvNeXt-B

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: paradigm · value: 0.4160
project: BSCCM

## Goal
Test whether central-nuclear/granule spatial magnification (`--dual-zoom 2`: full `128px` + `64x64` center zoom across all corpora) paired with a coarse-to-fine **Hierarchical Lymphocyte Head** (`HierLymphHead`: `P(Lymph) * P(T, B, NK | Lymph)` isolating `LymphoMNIST` `(T, B)` strictly inside `P(T,B,NK|Lymph)` so `L_NK`/`L_Neut` never drift) and **reclaiming `CD56` `ONLY_WF` dim NK positives** (`265` Draw-0 + `848` Draw-1 morphological lymphocytes) delivers sharper `T vs B vs NK` separation than flat 6-way classification (`N159` / `N157`).

## Plan
- **Hypothesis:** `LymphoMNIST` (`active_cols=(0,1)`) in a flat 6-way head lacks negative gradient against `NK`, while full `128px` resolution dilutes small `8–10 um` lymphocytes (`~20%` of frame area). Combining `HierLymphHead` (`--lin-hier-w 0.5`), `--dual-zoom 2` (extended cleanly to `EXT`, `EXT_CL`, `EXT_LP`), and `CD56` `ONLY_WF` reclaim (`--lin-reclaim-cd56 1`) on top of `N159`'s consensus gating/cosine/hard-negative stack will lift `T/B/NK` `bal3`, `T vs NK`/`T vs B` AUROC, and `NK`/`B` recall above `N157` and complement `N159`.
- **Baselines (`N157`, `N159`, `N144` dual-zoom):**
  - `N144` (`dual-zoom`): `min8 = 0.4211`, `CD123 = 0.5691`, `bal_raw = 0.6511`, `macro_prauc = 0.6826`.
  - `N157`: `min8 = 0.4400`, `bal_raw = 0.6624`, `macro_prauc = 0.6912`, `3-way T/B/NK bal3` (with `CrossFam`) `~0.722`.
- **Runs (`BSCCM_n160_s1_dz_hier_cc.cmds` & `BSCCM_n160_s2_dz_hier_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n160_s1_dz_hier_s{0,1}_{b10,b01}`): `ConvNeXt-B` (`B400`), `10` ep, `--bs 128 --lr 4e-4 --dual-zoom 2 --lin-hier-w 0.5 --lin-cosine-scale 12.0 --lin-consensus-gate 1 --lin-reclaim-cd56 1 --lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --ext-cleanet ... --ext-cleanet-donors "HD PBMC,HD BM 1,HD BM 2" --ext-cleanet-w 0.5 --ext-cleanet-lin-w 0.5 --ext-ifc ... --ext-w 0.5 --ext-lin-w 0.5 --ext-lin-packs lymphomnist --ext-lin-packs-w 0.5 --dataset-film 1 --save-ext-eval 1`.
  - Stage-2 (`n160_s2_dz_hier_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant dual-zoom polish (`--init-trunk-from` Stage-1 `ckpt.pt`, `--dual-zoom 2 --lin-hier-w 0.5 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 ...`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 improves 3-way `T/B/NK bal3` / `macro_prauc` / `T_vs_NK` / `B` & `NK` recall over `N157`/`N144` (`bal3 >= +0.025` or `bal_raw >= 0.675` or `CrossFam +N160` sets new highs) while keeping `CD123 >= 0.55`.
  - Kill if Stage-2 underperforms `N144` on both `bal_raw` (`< 0.651`) and `macro_prauc` (`< 0.680`), OR collapses `CD123 < 0.52`.
- **Novelty vs prior work:** First cross-corpus `dual-zoom=2` core-context integration paired with a factorized `P(Lymph)*P(T,B,NK|Lymph)` cosine hierarchy that isolates partial-label `(T,B)` datasets from `NK`/`Neutro` logits and reclaims dim `CD56` `ONLY_WF` lymphocytes.

## Changes
- Implemented `HierLymphHead`, `hier_ext_loss`, `reclaim_cd56` option in `bsccm/lineage.py`, and extended `--dual-zoom 2` across external datasets (`EXT`, `EXT_CL`, `EXT_LP`) in `scripts/train_lf.py`.

## Evidence
- **SLURM runs:** Stage-1 `16010015` (`01:59:01`) -> Stage-2 `16010566` (`00:27:14`), `/p/scratch/hai_1421/bsccm/runs/n160_s{1,2}_dz_hier_s{0,1}_{b10,b01}`.
- **Stage-2 per-seed & 2-seed ensemble vs `N144` dual-zoom (`BSCCM_n159_n164_scores.csv`, `BSCCM_n160_plot.csv`):**
  - `s0`: `min8 = 0.3935`, `mean8 = 0.6400`, `bal = 0.6413`; `s1`: `min8 = 0.4165`, `mean8 = 0.6467`, `bal = 0.6394`.
  - **2-seed `n160_s2_dz_ens2`:** `min8 = 0.4160` (`< N144 0.4211`), `mean8 = 0.6476` (`< 0.6653`), `CD123 = 0.5584`, `bal = 0.6414` (`< 0.6511`), `macro_prauc = 0.6332` (`< 0.6826`), `bal3 = 0.6480` (`CLEAN bal = 0.6747`).
  - **vs `N144` (2,000-FOV bootstrap):** `mean8 -0.0180` `[-.0284, -.0071]`, `p = 0.0000`; `bal3_raw -0.0629` `[-.1428, +.0158]`.
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1209-2.png)

## Outcome
**KILL (`WORSE` / below `N144` & `N159`):** Dual-zoom + factorized hierarchical head + `CD56 ONLY_WF` reclaim hurt multi-class PR-AUC (`0.6332` vs `0.6969`), `mean8` (`-0.0180` vs `N144`), and 3-way `T/B/NK bal3` (`0.6480` vs `0.7301` `N159`). Excluded from final ensembles.

## Outputs
- [BSCCM_n160_plot.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N160-dual-zoom-64px-core-context-and-hierarch/BSCCM_n160_plot.csv)
- `.agent-research/plots/min8_2026-12-17_1209-2.png`

## Next
