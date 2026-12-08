# N114 · Source-OOF cross-head stacked readout: ridge per target on all head outputs, fitted on held-out SOURCE split-2 predictions of an L plain model, applied to E12 / all-19 (B-vs-T and grp:CD45 borrowing)

type: exp · date: 2026-12-08 · status: done
goal_effect: flat · scale: module · value: 0.69303

## Goal

## Plan
PRE-REGISTERED 2026-12-08 12:20:04 CET before any N114 job (review N113 portfolio, module). Hypothesis: the member-shared error on HLA-DR (B-vs-T
identity, within predicted lymphocytes r .17/.15) and b01 grp:CD45 is partly recoverable from the OTHER heads (a test-fitted ridge lifts
HLA-DR .52->.61 / .45->.56, grp:CD45 .78->.85 / .66->.70; N113 agents/assumption_breaker.md); a ridge fitted on SOURCE data only keeps part.
Runs: n114_cnxl_plain_s0_ho2_{b10,b01} = the N110 L plain recipe (n099_cmd.py from n110_cnxl_plain_s0_<d>, seed 0) + --holdout-split 2
(source split-2 rows excluded from training; their predictions -> oof_preds.npz). 2 x 1 GPU (~35 min each).
Stacker (n114_score.py, written before the runs finish): per GOAL target j, ridge of the label on all 13 head outputs (label units) +
intercept, fitted on the source split-2 OOF rows labelled for j; alpha from {1e-2,1e-1,1,10,100} x n_j by 5-fold FOV-grouped CV within
those rows. Applied to a test prediction matrix P (13 heads): p'_j = stacker_j(P).
PRIMARY: GOAL(stacker applied to the E12 mean prediction) > .7021 (record bar). Kill: GOAL(stacked single) - GOAL(raw single) <= +.002
(the ho2 model's own test predictions) AND GOAL(E12 stacked) <= GOAL(E12) -> idea dead.
Secondary: all-19 stacked; per target / direction; stacker restricted to HLA-DR + grp:CD45 + CD19 + CD56 + CD123 (others raw);
paired field-bootstrap CIs vs E12. CAVEAT (gate XF2, 2026-12-08 17:57:51 CET): the OOF rows are held out from SUPERVISED fine-tuning only; the
L SSL encoder saw these source-draw images unlabelled (inductive rule intact), so OOF residuals may be slightly optimistic. Expected: +.003-.008 (ceiling +.016 test-fitted; HLA-DR granulocyte bias flips sign between draws).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
Runs: 1583732 n114_cnxl_plain_s0_ho2_b10, 1583733 n114_cnxl_plain_s0_ho2_b01 (1 H200 each, 16-30 min; RAM peak 166/175 GiB).
n114_score.py (pre-registered) -> n114_scores.csv: E12 .70084; E12 stacked (PRIMARY) .69303 (delta -.0078, 95% CI [-.0109, -.0047]);
5-weak-target stacker .69468; all-19 .70169, all-19 stacked .69415; single ho2 raw .67751, stacked .67703 (-.0005) -> KILL.

## Outcome
<!-- on close: bin/effect.sh -->
KILL (pre-registered). A ridge over all heads fitted on held-out SOURCE cells lowers every set (E12 -.0078 [-.0109, -.0047]); the head
relations learned on one draw do not hold on the other (K051: the B/NK <-> HLA-DR relation differs between draws). Plot
plots/goal-n114-sets_2026-12-08_1921.png; data n114_scores.csv, n114_goal_long.csv.

## Outputs
<!-- files in .agent-research/results/N114-slug/ + external absolute paths -->

## Next
