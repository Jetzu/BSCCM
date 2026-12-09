# N136 · Within-draw same-tube multi-slide optical invariance (latent CORAL + cross-slide 2D-FFT style mixing) and Horvitz-Thompson tail-stratified batching (3 seeds)

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: paradigm
project: BSCCM

## Goal
Eliminate slide-level optical nuisance using exact same-blood-tube aliquots within each BSCCM training draw (zero biological shift, zero per-slide heads that eat markers) while slashing rare-positive tail gradient variance (`CD123`, `CD19`) via unbiased Horvitz-Thompson importance-weighted tail stratification (N133 review portfolio #3).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 before any N136 code or GPU job (review N133 portfolio, paradigm).

### Hypothesis & Mechanism
1. **Exact within-draw multi-slide optical invariance (Outsider Idea 3):** Within a single BSCCM blood draw (`b == src_draw`), all 8+ single-antibody slides are aliquots of the **exact same donor blood tube** (zero biological composition shift — unlike cross-draw DANN K018). Any difference in the shared 1024-d latent distribution `p(h | slide = s)` across source-draw slides is 100% optical/slide nuisance!
   - **Multi-slide latent CORAL (`--slide-coral 0.1`):** within each training batch, penalize per-slide mean and per-channel variance deviation from the batch pooled latent (`mean_s ||mu_s - mu_all||^2 + ||sd_s - sd_all||^2` over slides with `>= 8` cells). Zero per-slide heads/FiLM, so it CANNOT absorb markers (unlike N128 K058).
   - **Cross-slide low-frequency 2D-FFT optical style mixing (`--fft-mix 0.5`, `--fft-rad 12`):** for 50% of training cells, compute `rfft2` on the normalized 24-ch LF stack and blend (`alpha ~ U(0, 0.5)`) the low-frequency amplitude spectrum (`r <= 12`, illumination/flat-field style; phase and high-frequency cell chromatin/granules untouched!) with a random cell from a DIFFERENT slide of the SAME training draw.
2. **Unbiased Horvitz-Thompson tail-stratified batching (`--ht-tail 4`, Red-Team Alt 3):**
   - Identify source-draw upper-tail cells (`y > q98` on each of the 8 single markers, strictly on `tr`!).
   - Oversample upper-tail cells `4x` per epoch AND scale their MSE loss weight by exact inverse inclusion probability `1 / 4 = 0.25` (100% mathematically unbiased MSE, 4-8x lower gradient variance on rare `CD123+` pDC/basophils and `CD19+` B cells).
3. **Weight EMA (`--ema 0.995`)** + **3 seeds (`s0, s1, s2`) x 2 directions** (`--w-cls 0` on `b01` per K056), paired against the EXACT same 3-seed `ConvNeXt-B400` plain control (`ctrl_b400_3s` from N134).

### Pre-registered Verdict Rules
- **PRIMARY:** 3-seed mean `min8(N136) > .411` (`GOAL.md` bar) AND `mean8(N136) >= mean8(ctrl_b400_3s) + .005` AND (`CD123(N136) >= CD123(ctrl_b400_3s) + .025` OR `CD123` 3-seed SD reduced by `>= 40%`).
- **Secondary:** 3-seed ensemble of N136, `Plain-5 + N136`, `E14-wcls0 + N136`, `N134 + N136`, per-marker deltas, and within-FOV `r`.
- **Kill:** 3-seed `mean8(N136) <= mean8(ctrl_b400_3s)` AND `CD123(N136) <= CD123(ctrl_b400_3s)`.
- **Compute:** 6 runs (3 seeds x 2 dirs) on 2 `dc-hwai` nodes (bundled cleanly with N134 / control s2 across 3 nodes = 14 runs total; ~3 GPU-h for N136).
- **Novelty:** First same-blood-tube multi-slide latent CORAL + cross-slide 2D-FFT optical style mixing + unbiased Horvitz-Thompson tail stratification in BSCCM.

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N136 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->

## Outputs
<!-- files in .agent-research/results/N136-slug/ + external absolute paths -->

## Next
