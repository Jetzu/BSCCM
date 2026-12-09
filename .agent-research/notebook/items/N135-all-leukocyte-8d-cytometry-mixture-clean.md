# N135 · All-leukocyte 8D cytometry mixture (Cleanet PBMC + S-BIAD452): per-cell heteroscedastic Bayesian decoding and observed-coordinate marginal likelihood MoE

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N135 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->

## Outputs
<!-- files in .agent-research/results/N135-slug/ + external absolute paths -->

## Next
