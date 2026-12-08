# N104 · Input-view diversity members: ConvNeXt-S fine-tunes that see only brightfield/DPC/phase or only darkfield channels (absent-channel masking), added to E8

type: exp · date: 2026-12-04 · status: done
goal_effect: flat · scale: paradigm · value: 0.6967

## Goal
Review N102: ensemble members built from the same full input and E8's own signal share its errors (residual r .93-.98 with E8). Members that see
DISJOINT input views (physically different contrast mechanisms: absorption/phase vs scattering) should make different errors by
construction - diversity that cannot come from distillation. User 12-04: "go on with as much compute as you need".

## Plan
PRE-REGISTERED 2026-12-04 before any N104 run. Recipe = the N085 ConvNeXt-S plain member (b10: n085_cnxs120_plain_s0 args, b01:
n083_cnxs120_s0 args; 120-ep in-domain SSL encoders, which were pretrained with random channel dropout) + --drop-led (absent channels:
data 0, presence plane 0). V_bf keeps Brightfield + DPC x4 (+ phase): drops DF_* (17) + LED119. V_df keeps the 17 darkfield patterns
(+ phase, which cannot be dropped without changing the stem): drops Brightfield, DPC x4, LED119. Seed 0, both directions (4 runs, ~3 H100-h).
AMENDMENT 2026-12-04 (gate XF3/AF1 by Codex + Gemini, reproduced: V_df keeps the DPC-derived phase plane, so the views are not
disjoint): --drop-led accepts PHASE (masks the phase plane + presence like an absent LED); added arm V_dfn = V_df + PHASE dropped
(b10, b01). PRIMARY unchanged (V_bf + V_df, as registered before launch); co-primary for the disjoint-view question: E8 + V_bf + V_dfn > .7021 (same bar, same kill <= .6967), AND a diversity check (gate
round-2 XF2): the mean per-target residual correlation between V_bf and V_dfn must be below the mean E8 member-pair residual
correlation (.902 b10 / .939 b01, N102 codex) - otherwise the views do not make different errors whatever the ensemble score.
DROP lists (pinned, gate AF2): V_bf = DF_50,DF_50_Bottom,DF_50_Right,DF_55,DF_60,DF_60_Bottom,DF_60_Right,DF_65,DF_70,DF_70_Bottom,
DF_70_Right,DF_75,DF_80,DF_80_Bottom,DF_80_Right,DF_85,DF_90,LED119; V_df = Brightfield,DPC_Bottom,DPC_Left,DPC_Right,DPC_Top,LED119;
V_dfn = V_df + PHASE. Caveats logged (pre-existing, baseline-identical): per-slide input scaling fitted on background pixels of all
slides incl. test slides (N005; gate XF1); v10 cofactors chosen with both draws (gate XF2).
PRIMARY: GOAL(E8 + V_bf + V_df, 10 equal members) > .7021. Secondary: each view alone; E8 + each view; residual correlation with E8;
paired field-bootstrap CI vs E8. Kill: E10 <= .6967.

## Changes

## Evidence
Jobs 1545126-1545129 (V_bf, V_df), 1545553/1545554 (V_dfn); runs /hnvme/.../runs/n104_<view>_<d>; n104_score.py (written before
results; N085 path made absolute) -> n104_scores.csv, n104_residual_corr.csv.
GOAL: E8 .6967; E8+V_bf+V_df (PRIMARY) .6967; E8+V_bf+V_dfn (co-primary) .6967; E8+V_bf .6968. Alone: V_bf .6438, V_df .6648,
V_dfn .6638 (full-input ConvNeXt-S single ~.67). Residual r: V_bf vs V_dfn .883 (b10) / .929 (b01) vs E8 member-pair mean .902/.939
(diversity check passes marginally - CAVEAT gate round 3 XF1: residual correlation is scale-sensitive, a rescaled copy of one view
would also pass, so this check alone cannot show complementary errors); views vs E8 .919-.967. Unrounded (scorer no longer rounds):
E8 .696730, PRIMARY .696664, co-primary .696698 -> both <= .6967 kill. Plot: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/plots/goal_2026-12-04_1151.png (ensemble arms; single-view scores in n104_scores.csv)

## Outcome
KILLED (E10 .6967 <= .6967, both primaries). Physically disjoint input views make only marginally different errors (residual r .88-.93):
disjoint views do not remove the shared error; whether it comes from label error or from information missing in every view is
not identified (gate b430310db0b03b1e XF5 counterexample). Darkfield alone carries almost
all the marker information (.665 vs ~.67 full input).
Registered paired CI (added after gate 6547a227 XF4; ens_boot.py from N108, 2000 paired test-field resamples per direction,
n104_boot.csv): PRIMARY E8+V_bf+V_df delta -.00007, 95% [-.00123, +.00143]; co-primary E8+V_bf+V_dfn -.00003, [-.00129, +.00129]
(independent RNG streams per direction, gate 001283853cc3b981 XF4).
<!-- then (registered projects with paper/): paper.sh si-add N104  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N104-slug/ + external absolute paths -->

## Next
