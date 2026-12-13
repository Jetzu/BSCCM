# N146 · Multi-donor external lineage expansion (BBBC045 13 donors + Guck OSF 3zkvw 100 sessions -> BSCCM 6-lineage & 15-donor ImageStream LODO)

type: exp · date: 2026-12-13 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N146 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N146 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N146-slug/ + external absolute paths -->

## Next
