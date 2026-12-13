# N146 · Multi-donor external lineage expansion (BBBC045 13 donors + Guck OSF 3zkvw 100 sessions -> BSCCM 6-lineage & 15-donor ImageStream LODO)

type: exp · date: 2026-12-13 · status: done
goal_effect: flat · scale: paradigm · value: 0.3748
project: BSCCM

## Goal
Test whether expanding supervised multi-donor training across newly packed external pure label-free datasets — **`BBBC045`** (13 human donors on Amnis ImageStream BF + DF/SSC, `100,105` gated cells across `{T, B, Mono, Neutro, Eosinophil}`, `ch3` fluorescence strictly excluded) and **`Guck OSF 3zkvw`** (`100` RT-DC BF sessions, `16,841` train + `1,703` test WBCs across all `{T, B, NK, Mono, Neutro, Baso, Eosinophil}`, `fl1-3` strictly excluded) — improves BSCCM 6-lineage classification / marker recovery AND ImageStream 15-donor cross-donor LODO transfer.

## Plan
PRE-REGISTERED 2026-12-13 (paradigm) BEFORE any `N146` SLURM submission.

### Hypothesis & Mechanism
- `N143` proved that neither single-draw OOF distillation (`min8 0.4016`) nor 2-donor ImageStream LODO regularization (`r_other_donor 0.5235`) breaks the cross-donor ceiling when only 1–2 donors are seen during supervised training.
- Unlike `N129` (unlabeled multi-corpus SSL, which failed `< 0.85` decorrelation because single-draw fine-tuning re-aligned errors to Draw-0/Draw-1), **joint supervised lineage training across 13+100+2 = 115 donor/session cohorts** anchors the shared encoder latent and shared 6-lineage classifier head directly to donor-invariant cellular morphology:
  - **Part 1 (`BSCCM + BBBC045 + Guck 3zkvw`, 3 seeds `s0..s2` x 2 dirs = 6 runs):** Add `bsccm/ext_lineage.py` + `--ext-lin-packs bbbc045,guck --ext-lin-packs-w 0.3` on top of our best BSCCM recipe (`N142-A` + `N137-A`: `--lineage-w 0.5 --lin-la-tau 0.5 --lineage-auc-w 0.25 --lin-reg-auc-mult 0.0 --lin-pos-w-cap 6.0`, `--w-cls 0` on `b01`). Dedicated 3-channel ConvNeXt stems feed the shared `ConvNeXt-B400` trunk and shared 6-lineage head. `BBBC045` (`N = 96,063` in `{T, B, Mono, Neutro}`) uses masked 4-class CE (`active_cols = (0, 1, 3, 4)`) so `NK` and `Baso` head weights receive **exact zero gradient**; `Guck` (`split == 0` ONLY, `N = 16,060`) uses 6-class CE (`active_cols = 0..5`). Class-balanced sampling mitigates rare-lineage imbalance.
  - **Part 2 (`15-donor ImageStream LODO`, 3 held-out `S-BIAD452` donors x 2 arms = 6 runs):** `BSCCM_train_imagestream_15donor_cc.py` compares `ifc_only` (2 training donors) vs `ifc_bbbc045` (2 `S-BIAD452` + 13 `BBBC045` = 15 training donors, same `[BF, BF, SSC/DF]` layout, `ConvNeXt-B` `DropPath 0.3, EMA 0.995`) evaluated on held-out `S-BIAD452` donor `4-lineage` (`T, B, Mono, Neutro`) and `5-lineage` (`+NK`) balanced accuracy, macro PR-AUC, and `T vs B` AUROC.
- **Baselines & Pre-registered Success/Kill Criteria:**
  - **Part 1 baseline:** 3-seed `N142-A [lin]` (`bal_raw 0.6643`, `macro_prauc 0.6704`, `pair_mean 0.9376`, `pair_b01 0.9263`, `min8 0.3920`) and `GOAL.md best` (`0.4128` -> `improved` requires `min8 > 0.4478`). Part 1 improves 6-lineage classification if 3-seed `bal_raw > 0.674` or `macro_prauc > 0.678` or `pair_mean > 0.941`.
  - **Part 2 bar:** Scaling from 2 to 15 same-instrument donors lifts unseen-donor 4-lineage/5-lineage balanced accuracy by `>= +0.030` over `ifc_only`.
  - **Compute:** Part 1 = 6 runs on 2 `dc-hwai` nodes (`~0.8` node-h); Part 2 = 6 runs on 2 `dc-hwai` nodes (`~0.25` node-h).

## Changes
- Implemented multi-donor external lineage dataset loader/trainer (`bsccm/ext_lineage.py` + `--ext-lin-packs bbbc045,guck --ext-lin-packs-w 0.3` in `scripts/train_lf.py`), ImageStream 15-donor LODO trainer `BSCCM_train_imagestream_15donor_cc.py`, scorer `BSCCM_score_n146_cc.py`, and figure builder `BSCCM_make_n146_fig_cc.py`.

## Evidence
- All 12 SLURM runs completed (`exit 0:0`, jobs `16000972`, `16000977`, `16000978`, `16001165` after clearing stale partial `s1_b10` checkpoint -> `n146_p1_s1_b10_v2`); scored in `.agent-research/results/N146-multi-donor-external-lineage-expansion-b/BSCCM_n146_{scores,seeds,confusion,pairs,plot,lodo_summary}.csv`, plot `.agent-research/plots/min8_2026-12-13_1316.png`.
- **Part 1 (`BSCCM + BBBC045 + Guck 3zkvw`, `n = 3` matched seeds):**
  - `N146[lin]` 3-seed mean: `min8 = 0.3748` (vs `N142-A = 0.3920`), `mean8 = 0.6588` (`0.6637`), `CD123 = 0.6006` (`0.5978`), `bal_raw = 0.6565` (vs `N142-A = 0.6643`), `macro_prauc = 0.6598` (`0.6704`), `pair_mean = 0.9263` (`0.9376`). Fails both BSCCM alignment and classification improvement bars (`ens3 [lin]`: `min8 0.3851`, `bal_raw 0.6481`, `macro_prauc 0.6716`; `Plain-5 + n146`: `GOAL 0.7072`, `mean8 0.6797`).
- **Part 2 (`ImageStream 15-donor LODO`, `ifc_only` 2 donors vs `ifc_bbbc045` 15 donors across `d0..d2`):**
  - 3-donor unseen mean (`ifc_only -> ifc_bbbc045`): `bal4_raw = 0.8303 -> 0.8334`, `prauc4 = 0.7809 -> 0.7894`, `bal5_raw = 0.7313 -> 0.7324`, `prauc5 = 0.6556 -> 0.6642`, `macro_r = 0.6773 -> 0.6812`, `auc_tb = 0.8280 -> 0.8221` (lifts `d0` `prauc5 +0.0357`, `bal4 +0.0144` & `d1` `bal4 +0.0078`; below `+0.030` mean bar due to shifted `d2`).

## Outcome
- `FLAT` on strict `GOAL.md` (`value = 0.3748`, `effect.sh N146 flat --value 0.3748 --scale paradigm`). Confirms that adding `13` external ImageStream donors + `100` RT-DC sessions helps same-modality donor PR-AUC modestly (`0.7809 -> 0.7894`), but cross-instrument morphology shifts do not lift BSCCM cross-draw `min8` or `6-lineage bal. acc.` over BSCCM-only `N142-A` / `N148` calibration.

## Outputs
- `bsccm/ext_lineage.py`, `scripts/train_lf.py`, `tests/test_BSCCM_ext_lineage_cc.py`
- `.agent-research/results/N146-multi-donor-external-lineage-expansion-b/BSCCM_{train_imagestream_15donor,score_n146,make_n146_fig}_cc.py`
- `.agent-research/results/N146-multi-donor-external-lineage-expansion-b/BSCCM_n146_{scores,seeds,confusion,pairs,plot,lodo_summary}.csv`
- `.agent-research/plots/min8_2026-12-13_1316.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N146_multidonor_expansion/`

## Next
- Closed cleanly. No running SLURM jobs remain. See `N141` / `N148` for next steps (re-scope `GOAL.md` around `CD19`/`CD56` label ceilings vs clinical 6-lineage classification + external multi-donor cohorts).
