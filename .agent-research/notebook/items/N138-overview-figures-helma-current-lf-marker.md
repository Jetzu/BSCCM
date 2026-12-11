# N138 · Overview figures (Helma): current LF->marker setup and results (E14-wcls0 per marker, label ceilings, per-cell E12, progress); data restored from HF

type: writing · date: 2026-12-11 · status: done
goal_effect: n/a · scale: ? · value: - · why: measurement

## Goal
User 2026-12-11: "restore figures and everything you need to make a few figures about the current setup as well as the current
results (only label free to markers)". Session on Helma (project otherwise on JURECA-DC since N122/N123); the JURECA session owns
N123-N137 (pulled to 61b367a..2509a7f before this item).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->
Four figure folders (pfig.deliver, paper + slide, Nature register), code by Codex (brief: results/N138-*/brief.md), gate by agy:
1. BSCCM_setup: protocol diagram (b10/b01, inductive SSL, min8 GOAL), member + ensemble diagram (E14-wcls0), labelled test cells per
   marker and draw.
2. BSCCM_per_marker: E14-wcls0 per marker (b10/b01 rings) vs N126 label-reliability ceiling, .80 line; heatmap of the N136 ensembles.
3. BSCCM_percell: predicted vs measured per cell, 8 markers, E12 (best ensemble with per-cell predictions on Helma; provenance
   check GOAL(E12) = .70084 first).
4. BSCCM_progress: legacy common-11 best over time by label era; min8 per attempt since the N125 re-base.

## Changes
Restored on Helma (2026-12-11):
- `~/bsccm_deliverables/` (83 files: old figures, reports, literature, result CSVs) streamed from HF `records/bsccm_records_2026-12-08.tar`
  (`home/bsccm_deliverables/`).
- New workspace `bsccm` (`/hnvme/workspace/v181bb10-bsccm`, 30 days): HF `derived/` and `predictions/` tars in `hf/`; extracted
  `targets_v5cx_v10.npz`, `cellmeta.npz`, `bsccm_index.parquet`, README.md, and `runs/` (all run predictions + result.json up to
  12-08; 1,322 inodes total). B400 / N123+ runs (E14, E14-wcls0 members) are not on HF: per-cell figures use E12.
- `~/BSCCM` fast-forwarded to origin/bsccm-work 2509a7f; BSCCM re-added to the work-log registry.

Figures by Codex (`delegate run codex --worktree`, 4 runs: brief.md, brief_rev1-3.md), integrated and inspected by Claude:
- rev1: progress panel shows the E14 baseline .376 + the .80 line instead of a best-so-far line (that line peaked at the 1-seed N128
  value .436); per-cell reduced to 2 folders (b10, b01) x 3 markers (CD16, HLA-DR, CD19); member box made generic; b10/b01 rings
  offset left/right, not encoded by ring size.
- rev2 (user: drop setup panel a, redesign the model panel): setup = one left-to-right model diagram (arch_triad style) + labelled
  test cells per marker and draw; new cell-type figure.
- rev3: removed the auxiliary class-head box (w_cls = 0 in E14-wcls0 b01 since N130, and the b10 C3 head is untrained, acc .31);
  cell-type merged into one figure (a 3-class confusion N106 FOV-held-out s0, b 10-gate recall, c new-draw lineage pairs: regression
  vs heads vs slide controls; N097/N098); the duplicate symmetric AUROC matrix dropped.
- fig5_marker_images_flow untouched (its montage source runs/n035/eval_split1 is not restored).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
- E12 rebuilt from the restored member predictions: common-11 GOAL .7008369 = archived .7008369 exactly (-3e-6 only vs the brief's rounded
  .70084; n = 39,435 evaluated cells = 13,113 b10 + 26,322 b01; E8/E10/E12 per direction all within 1e-4 of N110 `n110_scores_interim.csv`); `data/e12_check.csv`.
- Spot checks by Claude vs JURECA CSVs: E14-wcls0 per-marker means = N130; per-direction CD19 .3803/.4012, CD123 .6358/.6546,
  HLA-DR .5251/.4704 = N136 CSV; CD19 draw-1 test n = 722 (= K049); draw totals 137,961 + 274,980 = 412,941.
- cls3 labels exist only for draw-0 cells (9,432; 1,091 in split 2), so the cell-type panels are within-draw-0 FOV-held-out or
  decoded-marker (N097/N098) results, not classifier transfer to draw 1.
- Gate 6c594f6c (agy + claude/sonnet) PASS round 1 with 3 minor + 5 nits; all reproduced first-hand and fixed:
  CF1 the n048_v9_base/zoom2 ResNet-50 members train on targets_v5cx_cf150 (result.json b10+b01; 2 of 27 N130 cmds) -> setup
  caption + params; AF2 three ResNet-50 component runs use --zoom 2 (centre 64 px crop upsampled, train_lf.py:386) -> params;
  CF2 b01 recipe evidence column now names the E12 stand-in + N130 command source; CF3 per-marker b10/b01 now read from N136
  BSCCM_n136_per_marker.csv (asserted = N125 b10 and N130 mean to 1e-9) instead of 2 x mean - b10; CF4 every b01 B-cell pair has
  n_B = 10 and slide controls span .37-.63 -> caption; CF5 test-slide flat-field calibration (K048) -> setup caption;
  CF6 per-cell axes were square min-max ranges (CD19 cloud in 1/8 of the panel) -> per-axis 0.2-99.8 % ranges, out-of-range
  cells clipped into edge bins and counted in the caption (0-11 per panel); AF1 r, P, n in every per-cell panel legend.

## Outcome
Done (writing; no GOAL attempt). Six pfig folders delivered and landed (f189bd1): BSCCM_setup (diagram + labelled test
and training cells per marker and draw, added on user request), BSCCM_per_marker, BSCCM_percell_b10/b01, BSCCM_progress,
BSCCM_celltype; copies in ~/bsccm_deliverables/figures/current/. Gate: round 1 PASS 6c594f6c (3 minor + 5 nits, fixed), round 2
FAIL ed0f017e (AF1 major: progress panel a stopped at N130 although N128-N136 measured common-11 up to .70807; 7 minor; all
reproduced and fixed by Codex rev4), round 3 PASS e07013cb (forced delta). Round-3 minors left open (see Next).
Edits by Claude (small integration edits, per-cell axes, panel c, caption fixes); rev1-rev4 code by Codex.
<!-- on close: bin/effect.sh N138 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N138  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N138-slug/ + external absolute paths -->
- `results/N138-*/figures/BSCCM_{setup,per_marker,percell_b10,percell_b01,progress,celltype}/` (paper + slide PNG/SVG, .json, .md).
- `results/N138-*/data/*.csv` (20 sourced tables behind every panel); scripts `figures/current/make_*.py` + `common.py`.
- Copies: `~/bsccm_deliverables/figures/current/`.

## Next
- Round-3 minors (gate e07013cb), not fixed: common.table(data_dir) is unused by the N138 scripts (kept for N139 callers);
  progress panel a plots the post-N130 'E14-wcls0 + pooled' value at x = N128 (its item) and draws N136 as a new maximum for
  +3e-5; composite members combine two runs, the diagram shows one box; per-marker caption quotes only the CD19 no-detrend
  ceiling; setup caption omits the K048 calibration-swap GOAL drop (.6730 -> .6662).
- N139: in-depth figure set (user request 2026-12-11).
