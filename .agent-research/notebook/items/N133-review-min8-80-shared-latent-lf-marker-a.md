# N133 · Review: min8 >= .80 shared-latent LF-marker alignment after 5 stalled attempts (N127-N132)

type: review · date: 2026-12-09 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement
project: BSCCM

## Goal
Break the 5-attempt stall (N127, N128, N130, N131, N132) on the re-based GOAL.md target (`min8 >= .80` from one shared LF latent; best `.376` E14, noise `.0175`, bar `> .411`) with an honest diagnosis, external literature survey, outsider framing, and adversarial red-team audit.

## Plan
Follow `work-review/SKILL.md`: look-back (`attempts.md`, `declined.md`), diagnosis (`diagnosis.md`), 4 parallel independent agents (`agents/{lit_alignment,assumption_breaker,outsider,redteam}.md`), first-hand reproduction of red-team findings, synthesis (`ideas.md`), and a 3-item portfolio (`N134`, `N135`, `N136`) alongside running `N129`.

## Changes
- Reproduced red-team quantitative findings first-hand on `E14-wcls0` and `N132` predictions before finalizing `ideas.md`:
  - `HLA-DR` variance share: within-Lymph = 8.2% (`b10`) / 18.4% (`b01`) vs Mono+Gran = 69.9% / 66.2% (`LymOracle .615/.643` vs `GranMonoOracle .946/.900`).
  - `CD19 b01` (`n=722`, `sd=.312`): dropping top 10 cells halves `E14-wcls0` `r` (`.401 -> .213`); 1-seed swings reach `.060–.065` (CD19) and `.188` (CD123).
  - `N132 B_cnxb4_coexp`: `b10` HLA-DR rose `.479->.494` solely via `-10.5%` variance shrinkage (`Var(p) .466->.417`), while covariance dropped `-2.6%` (`.323->.315`).
- Same-family red-team note: Codex CLI unavailable on JURECA; findings were verified directly from saved arrays.

## Evidence
- Look-back & shared assumption: `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/attempts.md`
- Declined/refuted constraints: `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/declined.md`
- Diagnosis: `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/diagnosis.md`
- 4 agent reports: `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/agents/{lit_alignment,assumption_breaker,outsider,redteam}.md`
- Synthesis & ranked portfolio: `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/ideas.md`

## Outcome
DONE. Shared assumption broken: keeping raw global MSE on FOV-noisy 1-of-8 targets + lymph-only linear priors + 1-seed evaluations. Red-team proved 66-70% of HLA-DR variance is Mono+Gran (not Lymph), `b01` CD19 hinges on 10 cells (requiring >=3-seed evaluation), and `v10` FOV noise caps CD19/CD56 below .80 (K054). Portfolio opened: **N134** (`module`, Within-FOV GAR pairwise + demeaned loss on plain MSE B400, 3 seeds), **N135** (`paradigm`, all-leukocyte 8D cytometry mixture marginal likelihood + per-cell Bayesian decoding), **N136** (`paradigm`, within-draw same-tube multi-slide optical invariance + 2D-FFT style mixing + Horvitz-Thompson tail batching, 3 seeds), alongside running **N129** (multi-corpus SSL). Parked ideas 5–8 added to `TODO.md`.

## Outputs
- `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/{attempts,declined,diagnosis,ideas}.md`
- `.agent-research/results/N133-review-min8-80-shared-latent-lf-marker-a/agents/{lit_alignment,assumption_breaker,outsider,redteam}.md`

## Next
Execute portfolio N134, N135, N136 immediately on `dc-hwai` while `N129` (`15987565`) finishes SSL training.
