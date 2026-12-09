# N135 · All-leukocyte 8D cytometry mixture (Cleanet PBMC + S-BIAD452): per-cell heteroscedastic Bayesian decoding and observed-coordinate marginal likelihood MoE

type: exp · date: 2026-12-09 · status: done
goal_effect: worse · scale: paradigm · value: 0.3407
project: BSCCM

## Goal
Exploit the nonlinear, multimodal **all-leukocyte** (Lymph + Mono + Gran + pDC) 8D surface-marker manifold learned from external jointly-measured cytometry (`Cleanet HD PBMC` + `S-BIAD452` whole blood, excluding Cleanet BM) to lift `HLA-DR` across all 3 major lineages (addressing N133 K060: 66-70% of HLA-DR variance is Mono+Gran, not Lymph) and improve `min8`/`mean8` without hurting `CD19`/`CD56` or bottlenecking the image latent.

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 before any N135 code or job (review N133 portfolio, paradigm).

### Hypothesis & Mechanism
- N133 K060 proved within-Lymph is only 8.2%/18.4% of HLA-DR variance vs 69.9%/66.2% in Mono+Gran (`LymOracle .615/.643` vs `GranMonoOracle .946/.900`), and linear co-expression (`N127`, `N132`) fails across multimodal cell types.
- **Stage 1 (0 GPU-h CPU gate, runs FIRST):**
  1. Construct an **all-leukocyte 8D reference mixture** (`K = 24` full-covariance GMM, or separate Cleanet-PBMC + S-BIAD452-whole-blood GMMs stitched via their 5 shared markers `CD45, CD14, CD3, CD19, CD56` — strictly NO Cleanet BM and ZERO BSCCM test-draw data!). Calibrate each coordinate's marginal scale strictly on BSCCM **source-draw** labelled cells (`tr` only, strictly inductive!).
  2. Apply **per-cell heteroscedastic Bayesian posterior-mean decoding** (`p(y | z_i) proportional to exp(-sum_m (y_m - mu_{i,m})^2 / (2 sigma_m^2)) * p_ext(y)`) to existing `E14-wcls0` and `Plain-5` predictions, using exact closed-form Gaussian-mixture posterior expectation over the `K = 24` components (no MCMC noise, exact & instant in <5s on CPU!). Noise variances `sigma_m^2` are estimated strictly from source-draw model accuracy (or fixed a priori from `1 - r_src^2`, ZERO test-draw tuning!).
  3. **Stage 1 Gate (decides whether to launch Stage 2):** On `E14-wcls0`, Stage 1 lifts `HLA-DR` by `> +0.025` in BOTH draws (beating N127's `.522`) AND `CD19` does NOT drop by `> 0.005` AND `mean8 > E14-wcls0 + 0.005`. Also report `Plain-5` + Bayesian decoding.
- **Stage 2 (GPU training, only if Stage 1 passes OR reveals a clear all-leukocyte posterior mechanism):**
  - Keep the full 1024-d ConvNeXt-B400 shared latent `h` (`--w-cls 0` on b01) and attach a **Mixture-of-Experts readout** `q_psi(k | h)` + residual linear head `y_hat(h) = sum_k q_psi(k | h) mu_k + delta(h)`, trained with exact missing-data marginal log-likelihood `-log sum_k q_psi(k | h) N(y_{i,m}; mu_{k,m}, sigma^2_{k,m})` + global MSE anchor across all 8 markers and all lineages (2-3 seeds x 2 directions).

### Pre-registered Verdict Rules
- **PRIMARY:** `min8 > .411` (`GOAL.md` bar) AND `HLA-DR` beats baseline (`E14-wcls0 .4978` for Stage 1; `ctrl_b400_3s` for Stage 2) by `>= +0.025` in BOTH directions AND `mean8` beats baseline by `>= +0.005`.
- **Kill:** Stage 1 drops `CD19` by `> 0.01` OR fails to lift `HLA-DR` in both draws (in which case report Stage 1 honestly and test Stage 2 ONLY if a clear fix is identified, else close KILL).
- **Compute:** Stage 1 = 0 GPU-h (CPU ~2 min); Stage 2 (if gated in) = ~2–3 GPU-h.
- **Novelty:** First exact closed-form multimodal GMM Bayesian posterior-mean decoding and observed-coordinate marginal-likelihood MoE across all leukocytes in BSCCM.

## Changes
- Implemented `BSCCM_n135_stage1_cc.py` (0 GPU-h CPU gate): loads Cleanet `HD PBMC.fcs` (80k live CD45+ singlets, 7 markers, NO BM) + S-BIAD452 whole-blood `CD15+` granulocytes (40k cells, 5 shared markers + `Siglec8`), calibrates PBMC->PBMC and Gran->Gran marginals strictly on source-draw OOF (`n114_cnxl_plain_s0_ho2_{b10,b01}/oof_preds.npz`, zero test-draw data), fits K=24 full-cov all-leukocyte 8D GMM (`20 PBMC + 4 Gran`), estimates heteroscedastic error variances `sig2` strictly on source-draw OOF, selects `(align, tau)` on source-draw OOF, and computes exact closed-form Gaussian-mixture Bayesian posterior mean `E[y | z]` on `E14-wcls0` and `Plain-5`.

## Evidence
- Source-draw OOF selection (`BSCCM_n135_oof_selection.csv`, zero test-draw data): **every** Bayesian posterior setting (`quantile`/`affine`, `tau in {0.5, 1, 2, 4}`) degraded even same-draw OOF (`best mean8 = 0.6861` at `quantile, tau=0.5` vs `raw = 0.6914`; `min8 = 0.3350` vs `0.3512`; `HLA-DR = 0.6031` vs `0.6226`).
- Held-out test draw (`BSCCM_n135_stage1_scores.csv`, plot `.agent-research/plots/per-marker-r_2026-12-09_1749.png`):
  - `E14-wcls0 | raw`: `GOAL .7070`, `min8 .3908` (`CD19`), `mean8 .6766`, `HLA-DR .4978` (`b10 .5252 / b01 .4705`).
  - `E14-wcls0 | Bayes_locked(quantile, t=0.5)`: `GOAL .6975`, `min8 .3407` (`CD19 -0.0501`), `mean8 .6634` (`-0.0132`), `HLA-DR .4789` (`b10 .4765 [-0.0487] / b01 .4812 [+0.0107]`).
  - `Plain-5 | raw`: `GOAL .7061`, `min8 .4195`, `mean8 .6787`, `HLA-DR .4939` -> `Bayes_locked`: `min8 .3717`, `mean8 .6659`, `HLA-DR .4790`; `Bayes_affine(t=1.0)`: `HLA-DR .5084` (`b10 .5506 / b01 .4662`), `CD19 .3605` (`-0.059`), `mean8 .6617`.
- **Diagnosis of why Stage 1 failed (0 GPU-h saved 3 GPU-h):** (1) LF ensemble outputs `P` are already conditional expectations `E[y|x]` (shrunk by `r^2`), not noisy unbiased observations `y + eps`, so a Gaussian likelihood `N(y, R)` double-shrinks continuous within-subtype variation toward discrete GMM means; (2) `xfit` variance-stripping gives `CD19` a smaller raw MSE (`sig2 = 0.086` on `b10` OOF) than `HLA-DR` (`0.635`) despite having the lowest `r = 0.363`; (3) neither external dataset measures `HLA-DR` or `CD123` on granulocytes (`Cleanet` is PBMC-only; `S-BIAD452` lacks `HLA-DR/CD123/CD16`), where 66-70% of BSCCM `HLA-DR` variance lives (K060).
- Pre-registered Stage 1 gate & Kill criterion triggered (`dCD19 = -0.0501 < -0.01`, `dHLA_b10 = -0.0487`, fails even on same-draw OOF): **STOP at Stage 1 (KILL), do not burn Stage 2 GPU budget**.

## Outcome
**KILL / WORSE** (`min8 = 0.3407` vs `E14-wcls0 0.3908` / `GOAL.md best 0.376`; Stage 1 0-GPU-h gate failed cleanly, saving Stage 2 compute). See `.agent-research/plots/per-marker-r_2026-12-09_1749.png`.

## Outputs
- `.agent-research/results/N135-all-leukocyte-8d-cytometry-mixture-clean/BSCCM_n135_stage1_cc.py`
- `.agent-research/results/N135-all-leukocyte-8d-cytometry-mixture-clean/BSCCM_n135_oof_selection.csv`
- `.agent-research/results/N135-all-leukocyte-8d-cytometry-mixture-clean/BSCCM_n135_stage1_scores.csv`
- `.agent-research/results/N135-all-leukocyte-8d-cytometry-mixture-clean/BSCCM_n135_stage1_per_marker.csv`
- `.agent-research/results/N135-all-leukocyte-8d-cytometry-mixture-clean/BSCCM_n135_plot.csv`
- `.agent-research/plots/per-marker-r_2026-12-09_1749.png`

## Next
Focus GPU compute on N134 (within-FOV GAR + EMA), N136 (same-tube multi-slide invariance + HT tail batching), and N129 (multi-corpus SSL).
