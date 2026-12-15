# N158 · Review: Lymphocyte T/B/NK classification and shared-latent alignment after 5 flat attempts

type: review · date: 2026-12-15 · status: done
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Diagnose why 5 attempts (`N153`–`N157`) remained flat/worse on BSCCM `GOAL.md` `min8` (`< 0.4478`) and why lymphocyte classification (`B = 40.8–44.5%`, `NK = 50.0–73.2%`, `b01 T = 66.0%`) lags despite high within-lymphocyte AUROCs (`T vs B = 0.967/0.875`, `T vs NK = 0.891/0.870`, `B vs NK = 0.978/0.880`), and launch a 3-experiment portfolio (`N159`–`N161`) targeting those verified bottlenecks.

## Plan
1. Reproducible gate & error audit (`BSCCM_n158_lymph_diag_cc.py`) + `declined.md` + `attempts.md` + `diagnosis.md`.
2. Four parallel read-only subagents (`lit_lymphocytes`, `assumption_breaker`, `outsider`, `redteam`, noting `codex` CLI is unavailable so same-family agents were used).
3. Synthesize `ideas.md`, open tagged `N159` (`paradigm`), `N160` (`paradigm`), `N161` (`module`), and close `N158`.

## Changes
- Ran `.agent-research/results/N158-review-lymphocyte-t-b-nk-classification/BSCCM_n158_lymph_diag_cc.py` and generated `BSCCM_n158_gate_audit.csv` and `BSCCM_n158_lymph_errors.csv`.
- Synthesized `declined.md`, `attempts.md`, corrected `diagnosis.md` (with Red-Team fixes), `ideas.md`, and 4 subagent reports under `agents/`.

## Evidence
- **Shared assumption:** All 5 stalled attempts (`N153`–`N157`) assumed global FOV-offset-contaminated single-stain training gates (`ONLY_GLOB` `CD19`: `28.13%` Draw 0, `14.53%` Draw 1), capped binary prior log-odds calibration (`pos_w_cap=6.0`, `tau_la=0.5` -> `L_mix[NK]` mean `-3.498`/`-3.332` vs `T` `-1.570`/`-1.376`), myeloid-dominated unweighted negative pairs in `within_slide_pairwise_auc_loss`, unused Healthy Cleanet 5-lineage labels, and unzoomed `128px` lymphocyte fields.
- **Red-Team corrections applied before implementation:** Kept `CD16`/`CD14` on global gates (`75.4%`/`68.6%` of true Neutro sit in dense-neutrophil FOVs above `thr_wf`), reclaimed/masked `CD56` `ONLY_WF` (`265` Draw-0 + `848` Draw-1 `73–82%` morphological lymphocytes), replaced per-cell `autofl` decorrelation with FOV-mean `autofl` decorrelation so genuine LGL NK autofl (`0.70–0.82` AUROC) is preserved, switched Cleanet to healthy donors only (`HD PBMC, HD BM 1, HD BM 2`, dropping AML blasts), and tracked full unseen `Batch 1` `B` (`n=117`) alongside `split-2` (`n=10`).
- **Literature & dataset audit:** Open datasets `idr0120` (adherent T/NK synapses, no B) and `Zenodo 4738936` (mouse retina, non-WBC) rejected; `Aharoni 2025` (`10.1117/1.JBO.30.1.016007`) flagged as request-walled for the user.

## Outcome
- Review complete; opened portfolio `N159` (`paradigm`), `N160` (`paradigm`), and `N161` (`module`) and closed `N158`.

## Outputs
- `.agent-research/results/N158-review-lymphocyte-t-b-nk-classification/{attempts.md,diagnosis.md,declined.md,ideas.md,BSCCM_n158_lymph_diag_cc.py,BSCCM_n158_gate_audit.csv,BSCCM_n158_lymph_errors.csv}`
- `.agent-research/results/N158-review-lymphocyte-t-b-nk-classification/agents/{lit_lymphocytes.md,assumption_breaker.md,outsider.md,redteam.md}`

## Next
- Implement, unit-test, train (Stage-1 -> Stage-2), score, and visualize `N159`–`N161`.
