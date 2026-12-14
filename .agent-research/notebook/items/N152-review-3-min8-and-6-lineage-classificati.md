# N152 · Review 3: min8 and 6-lineage classification after 5 flat attempts (N146-N151)

type: review · date: 2026-12-14 · status: done
goal_effect: pending · scale: ?
project: BSCCM

## Goal
Diagnose why `N146–N151` remained below the `0.4478` `min8` statistical bar (`best 0.4128 + 2 * 0.0175`) and `67.5%` 6-lineage balanced accuracy despite setting new highs (`min8 0.4383`, `mean8 0.6827`, `GOAL 0.7090`, `Cleanet A8 0.4759`), verify cross-family SuperBloom-L bottlenecks without test-draw leakage, and design a Red-Team-audited portfolio (`N153`–`N155`).

## Evidence
- **Diagnostics:** `BSCCM_n152_diag_cc.py` -> `BSCCM_n152_led_weights.csv`, `BSCCM_n152_head_mismatch.csv`, `BSCCM_n152_ensemble_sweep.csv`.
- **Subagent Reports:** `agents/lit_review.md`, `agents/assumption_breaker.md`, `agents/outsider.md` (isolated, same-family), `agents/red_team.md`.
- **Key Red-Team Corrections to Initial Diagnosis:**
  1. `timm Eva` (`SuperBloom-L`) already uses `global_pool='avg'` (196 patch tokens), NOT `[CLS]`-only; apparent `w_cv = 0.08` vs `Cytoland` `0.34` was a `122x` init-norm scaling ratio, and raising stem LR risks overfitting batch-varying `LED119` (`K049`).
  2. Initial diagnostic `0.6869 bal_raw` (`fuse_reg_lin`) was largely per-test-draw `z_col(P)` leakage; strictly source-draw `Y[tr]` normalization gives `0.6709` (`macro_prauc 0.6957`).
  3. True ViT-L bottlenecks: coarse `14×14` token grid at `224px` (blurring fine granules), zero `--fft-mix` / `--slide-coral` / `--diag-aug` (`slide_ctrl 0.0489`), reliance on `LED119`, BSCCM `CD19` FOV noise (`K054`), and diluting ConvNeXt logits in naive 50/50 averages.

## Outcome
- **Shared Assumption (`attempts.md`):** *"All 5 attempts assumed naive unweighted averaging of raw outputs from single-view 24-ch or RGB-adapted encoders trained with uniform low stem LR on noisy BSCCM `CD19` slide labels suffices without cross-family source-calibrated stacking (`reg` + `lin` + Cleanet prior) or optical-stem specialization."*
- **Portfolio Selected (`ideas.md`):**
  - `N153` (`module`): Stage-2 BSCCM polish of Multi-Corpus SuperBloom-L (`n151_sbl_mc`) + strictly source-draw-calibrated cross-family ensemble (`ConvNeXt + ViT-L + Cleanet HLA-DR prior`).
  - `N154` (`paradigm`): High-resolution (`448px`, `28×28` DINOv3 RoPE tokens) + slide/illumination regularized `SuperBloom-L` (`--drop-led LED119 --fft-mix 0.5 --slide-coral 0.02 --diag-aug 0.5 --led-drop 0.0`).
  - `N155` (`paradigm`): FOV-noise-invariant `within-FOV GAR` on noisy `CD19`/`CD56` + clean-target MSE + training-time Cleanet `HLA-DR` co-expression prior.

## Outputs
- `.agent-research/results/N152-review-3-min8-and-6-lineage-classificati/{attempts,declined,diagnosis,ideas}.md`
- `.agent-research/results/N152-review-3-min8-and-6-lineage-classificati/BSCCM_n152_{diag_cc.py,led_weights.csv,head_mismatch.csv,ensemble_sweep.csv}`
- `.agent-research/results/N152-review-3-min8-and-6-lineage-classificati/agents/{lit_review,assumption_breaker,outsider,red_team}.md`

## Next
- Launch `N153` and `N154` (then `N155` if budgeted) and evaluate strictly inductive cross-family SuperBloom-L + ConvNeXt ensemble integration.
