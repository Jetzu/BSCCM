# N138 brief: overview figures of the current BSCCM label-free -> marker setup and results

## Goal
The user asked for "a few figures about the current setup as well as the current results (only label free to markers)".
Write the figure code and render four figure folders with the house figure library pfig (paper + slide version, .md caption).
Scope is ONLY label-free (LF) image -> surface-marker prediction. Nothing about Giemsa, clinical smears (PBC/MLL23), virtual
staining or lineage-only side tracks.

## Read first (all in the repo worktree unless absolute)
- `.agent-research/notebook/GOAL.md` (current metric: min over 8 single markers of per-marker Pearson r, each = mean of b10 and b01;
  target .80; legacy metric common-11 reported alongside), `.agent-research/notebook/HANDOFF_2026-12-08.md` sections B0 (dataset),
  B2 (legacy GOAL history), `.agent-research/notebook/INDEX.md` (rows N125-N137), `.agent-research/notebook/KNOWLEDGE.md`
  (K049, K052, K054, K056, K057, K058).
- Figure library rules: `/home/hpc/v181bb/v181bb10/.claude/skills/paper-figures/SKILL.md` and `CAPTION_STYLE.md` there; import with
  `sys.path.insert(0, '/home/hpc/v181bb/v181bb10/.claude/skills/paper-figures'); import pfig`. Deliver every figure with
  `pfig.deliver(build, stem=..., venue="nature", ...)`; never a raw savefig; never weaken a check. Project colours:
  `pfig.colors(..., root=<worktree>)` (figures/colors.json).
- Existing overview figure code for style and data handling: `figures/overview/make_*.py`, `figures/overview/CAPTIONS.md`.

## Data (restored on Helma; read-only for you)
`/hnvme/workspace/v181bb10-bsccm` (= `BSCCM_WORK`): `targets_v5cx_v10.npz` (v10 labels Y, mask), `cellmeta.npz`,
`bsccm_index.parquet`, `runs/<run>/{eval_preds.npz,result.json,...}` for every run up to 2026-12-08 (no B400 / N123+ runs: those
exist only on the other cluster). Scorers that already read these paths: `.agent-research/results/N085-*/n085_score.py`
(member loaders `L`, `comp`, `score`), `.agent-research/results/N110-*/n110_score.py` (E8/E10/E12 sets; E12 =
`--b400-failed` path). Result tables in git: N125 `e14_per_marker_r.csv`, N126 `BSCCM_per_marker_ceiling_cc.csv`,
N130 `n130_per_marker.csv` / `n130_members_b01.csv` / `n130_scores.csv`, N136 `BSCCM_n136_scores.csv`, and the score CSVs of
N126-N137 for the progress panel, `figures/overview/data/progress.csv` (legacy history).

## Figures (design is decided; you implement, verify every number, and may adjust layout to pass pfig checks)
Render into `.agent-research/results/N138-overview-figures-helma-current-lf-marker/figures/` with stems `BSCCM_<name>`
(one folder per figure, as pfig.deliver makes them). Scripts: `figures/current/make_<name>.py` (+ one shared helper module if
useful), each runnable as `python figures/current/make_<name>.py [--out DIR]`. Every compiled input table goes to
`.agent-research/results/N138-*/data/<name>.csv` with a `source` column (file + row/column it came from).

1. `BSCCM_setup` - the current setup.
   a. Protocol diagram (pfig.diagram): two blood draws; per direction b10 (train draw 1 -> test draw 0) and b01 (train 0 -> test 1):
      SSL pretraining on SOURCE-draw LF images only (inductive), fine-tuning on source-draw marker labels, prediction on the test
      draw's split-2 cells, per-marker Pearson r, mean over b10/b01, GOAL = min over the 8 single markers (target .80). Real counts
      (cells per draw; labelled test cells) computed from the data files.
   b. Model diagram: one ensemble member (input [B, 24, 128, 128] = 23 LED patterns + phase; SSL-initialised ConvNeXt encoder;
      pooled embedding; linear regression heads with masked MSE; auxiliary cell-class head and its weight, 0 for b01 since N130)
      and the ensemble (equal-weight mean; E14-wcls0 = 14 members per direction: list the member families with counts as given by
      n110_score.py / N130). Every number (dims, parameter counts, number of targets, epochs) must come from result.json args,
      configs or code; if a value cannot be verified, leave it out.
   c. Labelled TEST cells per single marker and test draw (grouped bars, counts; `pfig.no_stats` with the reason "counts, not
      replicates"). This shows why some markers are fragile (e.g. CD19 in draw 1).
2. `BSCCM_per_marker` - current results per marker.
   a. Per-marker r of the best legacy ensemble E14-wcls0: bar = mean over the two directions, rings = b10 and b01 values, next to a
      grey bar of the label-reliability ceiling per marker (N126 `rmax_mean_primary`, an upper bound); dashed threshold line at the
      .80 target. If per-direction values of E14-wcls0 are not in the tables for every marker, recompute them only if possible from
      files you have; otherwise use E14 (N125 table) for the rings and say so. (b10 of E14-wcls0 equals E14: only b01 members were
      rebuilt.) Two directions are not replicates: `pfig.no_stats` with that reason.
   b. Heatmap (values printed) of the ensembles compared in N136 (`BSCCM_n136_scores.csv`: E14-wcls0, Plain-5, E14-wcls0 +
      n136_ens3, Plain-5 + n134 + n136 and any other ensemble row there) x the 8 markers, plus min8 and mean8. If a value repeats
      panel a, declare `repeat_ok` with the reason.
3. `BSCCM_percell` - what the per-marker r means per cell. Predicted vs measured (density/hexbin, Pearson r and n on each panel via
   `corr=`/`corr_note`) for the 8 single markers on the held-out test cells, per direction, from the E12 ensemble (the best
   ensemble whose per-cell predictions exist on Helma). Provenance check FIRST: rebuild E12 exactly as n110_score.py does and assert
   its common-11 GOAL equals 0.70084 (+-1e-4) before plotting; write the check to `data/e12_check.csv`. Caption must state that E12
   (12-08) is shown because E14-wcls0 per-cell predictions are only on the other cluster. Split into more than one figure folder
   (e.g. per direction) if pfig's slide rules require it.
4. `BSCCM_progress` - how we got here.
   a. Legacy common-11 GOAL, best so far over time (step line + rings per record, colour = label version; re-bases visible as colour
      changes; .70 target dashed), from progress.csv + HANDOFF B2 + N110 E14 .70325 + N130 E14-wcls0 .70703.
   b. Current GOAL (min8) per attempt since the re-base (N125 baseline E14 .376, then N126-N137 where a min8 was measured; single
      model vs ensemble distinguished by colour), best-so-far step line, .80 target dashed. Each value with its source file in
      data/progress_min8.csv; skip items without a measured min8 and list them in the .md.

## Rules
- Numbers only from files; quote sources in the .md (method/params). No invented values. Captions in the journal register (Nature).
- Write only inside your worktree. Scratch (MPLCONFIGDIR, caches, temp files) under `/tmp/n138_codex/`, deleted at the end. No pip
  installs; use `/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python`. Do not copy the data files into the repo.
- Do not commit. Do not touch `.agent-research/notebook/` except reading.
- Run every script to completion; look at each paper PNG; fix what pfig refuses.

## Handback
List: scripts written, data CSVs, figure folders, the E12 provenance check result, every number you could NOT verify (and what you
did instead), and the exact commands you ran with exit codes.
