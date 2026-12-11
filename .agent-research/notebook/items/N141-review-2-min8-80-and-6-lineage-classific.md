# N141 · Review 2: min8 >= .80 and 6-lineage classification after 5 flat attempts (N134-N140)

type: review · date: 2026-12-11 · status: done
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Break the 5-attempt stall (N134–N140) on BOTH `min8 >= 0.80` LF->marker alignment and 6-lineage WBC classification via independent red-team diagnostics, first-hand reproduction, and a 3-item multi-scale portfolio (`N142`–`N144`). Note: Codex CLI unavailable on JURECA; 4 parallel `self` subagents used (`lit_search`, `assumption_breaker`, `outsider`, `redteam`).

## Plan
1. Write `declined.md`, `attempts.md` (with shared-assumption statement), and `diagnosis.md`.
2. Dispatch 4 parallel review agents (`agents/lit_search.md`, `agents/assumption_breaker.md`, `agents/outsider.md` [no `diagnosis.md`], `agents/redteam.md` [no `codex`, python verification on disk]).
3. Reproduce headline red-team findings first-hand via `python3 -I` on saved `eval_preds.npz` & `targets_v5cx_v10.npz`.
4. Synthesize `ideas.md`, park unchosen candidates in `TODO.md`, open portfolio `N142` (`paradigm`), `N143` (`paradigm`), `N144` (`module`), and close `N141` via `review-close.sh N141`.

## Changes
- **Shared assumption attacked:** All 5 attempts (N134–N140) assumed a single ConvNeXt-B400 student must learn 8 markers from BSCCM's sparse 1-of-8 regression labels (`~0–2` rare positives per batch) and/or classify 6 mutually-exclusive lineages via uncalibrated 1-vs-rest binary focal heads derived from censored single-stain gates.
- **First-hand Red-Team Reproduction (`task-917`, falsified naive N142/N143 assumptions BEFORE GPU spend):**
  - `b01` gate prevalences sum to `1.0378` (`> 1.0`, violating mutual exclusivity), while `b10` sums to `0.9112` (`~8.9%` unlabeled eosinophils/double-negatives); on `S-BIAD452`, `39.48%` of `CD56+` are `CD3+` NKT (`redteam.md`).
  - `b01 CD3` is `46.7%` left-clamped at `-0.463`, pulling GMM valley to `-0.143`; fixing `b01 CD3 > 0.30` lifts `n137a_ens3 [reg]` `bal6_b01` to `0.6396` vs `n140a_ens3 [lin]` `0.6392`.
  - Oracle test-set additive bias (`argmax_c (S_c + b_c)`) yields `n140a_ens3 [lin] = 0.6855` vs `n137a_ens3 [reg] = 0.6816` (`+0.0039` only), proving 1-of-6 calibration alone does NOT jump `bal_acc6` to `0.74–0.80`; `N140`'s sparse `pos_weight=20` focal + AUC loss hurt `b01` (`b01 T_vs_B -0.102`, `own_B 0.842 -> 0.785`).
  - Interim `N129` `b01` runs (`n129_ens4_reg`) reach `mean8 0.6727`, `resid_E14 0.9761` (`>= 0.88` kill gate).
- **Portfolio Selected (`N142`, `N143`, `N144`) & Rejected Ideas:**
  - `N142` (`paradigm`): Uncensored inductive multi-label focal (`mlabel`) vs. 7-class (`+Other/Eos`) Surrogate Complementary Softmax (`compl7`), both with `--lin-reg-auc-mult 0.0` + Menon logit adjustment on `N137-A ConvNeXt-B400`, evaluated on fixed uncensored gates (`b01 CD3 > 0.30`), inductive thresholds, PR-AUC/AUROC, and cross-donor `S-BIAD452`/`Cleanet`.
  - `N143` (`paradigm`): Strict 3-fold source-OOF (`--holdout-split`) `Plain-5` multi-architecture dense distillation (no `tpfov`/`cytoland`, single-seed eval vs `n137a_s0`) + `S-BIAD452` 3-donor LODO check of `N137-A` regularization.
  - `N144` (`module`): Frozen-`h` MoE/MLP probe (`<0.1 GPU-h`) followed by `--dual-zoom 2` core/context view + nonlinear MoE/prototype decoder + SCIP morphological auxiliary.
  - Parked in `TODO.md`: steerable NA-ring/Mie-slope basis + $D_4$ equivariance, external 24-GMM marginal likelihood + FIFO `1-r`, AGRE-KD empty-FOV teacher pruning + HCD nuisance branch, split `[z_shared, z_LF-only]` 3-instrument encoder, masked DF/Laplacian SSL.
- **Review #2+ Goal Re-Scoping Options (while keeping work moving):** `min8 >= 0.80` on raw BSCCM `v10` labels is bounded unconditionally `< 0.80` by FOV background error (`N126`: `CD19 r_max <= 0.749`, `CD56 <= 0.763`) and cross-donor `S-BIAD452` shifts (`0.451–0.540`). Concrete re-scopings: (1) Cross-donor jointly-measured `S-BIAD452` + `Cleanet` marker alignment + BSCCM 6-lineage classification (`bal_acc`, `PR-AUC`, `pair_mean`), (2) `min` over model-limited BSCCM markers (`HLA-DR, CD123, CD45, CD3`) + `wf_min8` (`> 0.52`), or (3) v11 local-background relabeling of `CD19`/`CD56` validated against unstained null + external flow.

## Evidence
- `agents/{lit_search,assumption_breaker,outsider,redteam}.md`, `declined.md`, `attempts.md`, `diagnosis.md`, `ideas.md` in `.agent-research/results/N141-review-2-min8-80-and-6-lineage-classific/`
- First-hand `python3 -I` reproduction (`task-917`): `b10` gate sum `0.9112`, `b01` gate sum `1.0378`, `b01 CD3` clamped `46.7%` -> GMM `-0.1430`, fixed `CD3 > 0.30` `bal6_b01` `n137a_ens3 0.6396` vs `n140a_ens3 0.6392`, oracle additive bias `0.6855` vs `0.6816`.

## Outcome
- Review closed (`review-close.sh N141`); portfolio `N142` (`paradigm`), `N143` (`paradigm`), `N144` (`module`) launched, beginning with `N142` & monitoring `N129` `mc200_ex0`.

## Outputs
- `.agent-research/results/N141-review-2-min8-80-and-6-lineage-classific/` (`attempts.md`, `declined.md`, `diagnosis.md`, `ideas.md`, `agents/{lit_search,assumption_breaker,outsider,redteam}.md`)
- `.agent-research/notebook/items/{N142,N143,N144}-*.md` and `.agent-research/notebook/TODO.md`

## Next
- Check `N129` `mc200_ex0` (`15996329`) -> launch `BSCCM_N129_ft10b`.
- Pre-register, implement, test, and run `N142` (`mlabel` vs `compl7`, `--lin-reg-auc-mult 0.0`).
