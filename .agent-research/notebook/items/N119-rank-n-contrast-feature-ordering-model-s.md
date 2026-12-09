# N119 · Rank-N-Contrast feature ordering (model-side LF-marker alignment): per-target RNC projection loss on the ConvNeXt-L plain recipe, 2 weights x 2 directions

type: exp · date: 2026-12-08 · status: done
goal_effect: flat · scale: module · value: 0.70128

## Goal

## Plan
PRE-REGISTERED 2026-12-08 18:48:41 CET before any N119 code change in train_lf.py or job (user 2026-12-08: "focus on improving the alignment between the
labelfree images and the markers"). Label-side alignment is exhausted (N118, K050); the remaining error is model-side and member-shared
(K049: within-lymphocyte HLA-DR r .17/.15, missing B-vs-T identity). Hypothesis: MSE on a pooled population is dominated by between-lineage
variance; Rank-N-Contrast (Zha et al., NeurIPS 2023, arXiv 2210.01189; replication arXiv 2411.16298; claims robustness to distribution
shift) orders the FEATURES by every pair's label distance, giving within-lineage order the same weight as between-lineage order.
Code: bsccm/rnc.py (per-target linear projection 1536 -> 128, RNC loss with L2 feature similarity, L1 label distance, tau 2, exact ties,
min 8 labelled cells per target per batch; tests/test_rnc.py 5/5 incl. a literal double-loop reference) + train_lf.py --rnc 'w=W'
(single string option, default '' = off; loss = MSE + w_cls CE + W x mean over targets of RNC on the pooled feature h). Same guards as
the N114-N116 options. The RNC heads are training-only (predictions unchanged in form).
Runs (1 seed, screen): n119_cnxl_plain_rnc{02,10}_s0_{b10,b01} = n110_cnxl_plain_s0_<d> recipe (seed 0, same data order) + --rnc w=0.2 (PRIMARY
arm) / w=1.0 (secondary arm). 4 x 1 GPU (~1 h each incl. RNC overhead).
PRIMARY: GOAL(E12 + RNC w=0.2 member as 13th) > .7021 AND > GOAL(E12 + L plain s4) (ordinary-member control, as N115).
Kill: both arms' single GOAL <= .6785 (8 L plain seeds mean) AND within-lymph r of HLA-DR and CD19 not above the paired control in both directions.
Secondary: single vs paired control n110_cnxl_plain_s0 (.67679) and vs mean + 2 sd of 8 seeds (.6851); within-lineage r (N116 test gate)
per target; residual r with L plain s0; the w=1.0 arm on the same rules (descriptive; the primary arm is fixed a priori).
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

AMENDMENT (gate bc525c50 AF3/AF2, before any N119 job): the Plan's 'label-side alignment is exhausted (N118, K050)' is WITHDRAWN (K050
corrected: registration is not the lever, tight-aperture labels unresolved -> N121); the hypothesis does not depend on it. Kill-rule
mechanism clause made strict: ONE arm must beat the paired control on HLA-DR and CD19 within lymph in BOTH directions.

## Changes
Submitted 2026-12-08 19:23 CET (gate PASS bc525c50, launch files byte-identical): 1583840 n119_cnxl_plain_rnc02_s0_b10, 1583841 rnc10_s0_b10,
1583842 rnc02_s0_b01, 1583843 rnc10_s0_b01 (preempt, 1 GPU each, ~1 h; GPU because ConvNeXt-L fine-tuning; wandb offline, synced by
the runs/*/wandb cron). Score: .agent-research/results/N119-rank-n-contrast-feature-ordering-model-s/n119_score.py after all 4 result.json exist.
CANCELLED 2026-12-08 19:26 CET before start (deliberate: cluster move; sacct Start=None). Not run; pre-registration stands.
Resubmit on the new cluster with n119_submit.sh (see HANDOFF_2026-12-08.md Part C).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
RUN (JURECA dc-hwai, N123 job 15984133, 4 x 1 H100, 2026-12-09, seed 0, same recipe as n110_cnxl_plain_s0_<d> + --rnc w=W):
runs/n119_cnxl_plain_rnc{02,10}_s0_{b10,b01}. Scored with `python3 -I n119_score.py` (.agent-research/results/N119-rank-n-contrast-feature-ordering-model-s/n119_scores.csv,
n119_per_target.csv, n119_within_lineage.csv, n119_resid_corr.csv).
PRIMARY: GOAL(E12 + RNC w0.2) .70128 (b10 .71109, b01 .69147) vs bar .7021 -> FAIL; vs control E12 + L plain s4 .70110: diff +.00018,
95% CI [-.00063, +.00093] (no difference). Singles: RNC w0.2 .67644, w1.0 .67133 vs paired control L plain s0 .67679 and 8-seed mean .67846
(sd .00365) -> both arms below the seed mean. Within-lymph (n119_within_lineage.csv): w0.2 HLA-DR b10 .230 vs control .191 (up), CD19
b10 .471 vs .493 (down); the strict mechanism clause (one arm above control on HLA-DR AND CD19 within lymph in BOTH directions) is False.
SIDE DIAGNOSTICS (Claude, 2026-12-08, before any N119 job; descriptive, test labels only READ for diagnosis, nothing fitted on them;
.agent-research/results/N119-rank-n-contrast-feature-ordering-model-s/probe/): (1) n119_lymph_probe(.csv, _grouped.csv): frozen n051 R50 features, ridge on source gated-lymph cells -> test
within-lymph r is no better than the model's own head (HLA-DR .159 vs .194 b10, .119 vs .100 b01): the readout is not the bottleneck
for in-sample features; source CV r .72/.55 is in-sample (encoder trained on those cells; FOV-grouped CV identical).
(2) n119_oof_vs_test_b01.csv (N114 ho2 OOF = held-out source split-2, never trained): within-lymph r HLA-DR .440 held-out source vs .097
test draw; CD123 .697 vs .351; grp:CD45 .395 vs .155 -> cross-draw shift, not missing information.
(3) n119_ref_within_lymph.csv: draw-1 within-lymph HLA-DR r: inductive .100 (R50) / .133 (L) vs both-draw reference N106 .651/.655 and
N109 matched control .633 (overall .41-.43 vs .56-.58) -> the draw-1 signal is learnable from draw-1 data, NOT label noise. Caveat (gate 7e2f21a0 AF2/CF6):
like-for-like on draw 1 only, and each model is scored on its own predicted lymphocyte gate (n_lymph 759-847) -> gate-sensitive.
(4) n119_hladr_mechanism.csv: draw-1 gated lymph, r(HLA-DR label, inductive-L head): HLA-DR .182, CD19 .368, CD56 -.417; on held-out
draw-0 cells: HLA-DR .399, CD19 .358, CD56 .031 -> B-vs-NK identity sits in the CD19/CD56 heads but is not routed to HLA-DR; the
lymph HLA-DR <-> CD56 relation differs between draws (biology/labels of the two draws differ, not only images).

## Outcome
<!-- on close: bin/effect.sh N119 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N119  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->
KILL by the pre-registered rule: both singles <= .6785 (.6764, .6713) and the within-lymph mechanism clause is False. As a 13th
member, RNC adds the same as an ordinary seed (+.0002 vs control, CI spans 0). Rank-N-Contrast feature ordering does not route
B-vs-T identity to HLA-DR. Model-side contrastive ordering on BSCCM labels alone is closed.

## Outputs
Plot: .agent-research/plots/common-11-r_2026-12-09_0838.png (data: .agent-research/results/N119-rank-n-contrast-feature-ordering-model-s/n119_plot.csv; per direction b10/b01 as paired points)
<!-- files in .agent-research/results/N119-slug/ + external absolute paths -->

## Next
