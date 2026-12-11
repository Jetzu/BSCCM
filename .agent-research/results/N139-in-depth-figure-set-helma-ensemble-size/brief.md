# N139 brief: in-depth figure set for BSCCM label-free -> marker prediction (Helma)

User request (2026-12-11): "make a lot more figures, that also show other stats and go more in-depth". Scope: label-free (LF) ->
surface-marker prediction only. Companion to N138 (Fig. 1-5, landed in `figures/current/` and
`.agent-research/results/N138-overview-figures-helma-current-lf-marker/`). Read the N138 scripts first and reuse
`figures/current/common.py` (DRAWS, MARKERS, test_rows, marker_indices, source(), table(), output_dir(), E12 reconstruction in
`make_percell.py:load_e12`). Do not edit files outside your out dir.

## Where things are
- Repo (read only): `/home/hpc/v181bb/v181bb10/BSCCM` (notebook `.agent-research/notebook/` GOAL.md, KNOWLEDGE.md, items/;
  results `.agent-research/results/N0xx-N137*/`; training code `scripts/train_lf.py`).
- Data (read only): `/hnvme/workspace/v181bb10-bsccm/`: `targets_v5cx_v10.npz` (Y, mask, names, batch, split, fov, slide,
  cls3, cls10, hist_row, ...), `cellmeta.npz` (pos_x, pos_y, slide), `bsccm_index.parquet`, `runs/<run>/result.json`
  (args, final, log = 10 per-epoch dicts of held-out r/n per target, n_train, n_eval) and `runs/<run>/eval_preds.npz`
  (P [n_eval, 13], G = row ids into targets, C3). 304 runs have eval_preds. B400 (n110_cnxb4_*) and N123+ runs are NOT on Helma.
- Metric: GOAL = min over 8 single markers (CD45, CD123, CD19, CD56, CD14, CD16, HLA-DR, CD3) of per-marker Pearson r, each the
  mean of b10 (train draw 1, test draw 0 split 2) and b01 (train draw 0, test draw 1 split 2). mean8 alongside; legacy
  common-11 where the source reports it. Single-seed noise sd .0175 (GOAL.md).
- Latest ensemble with per-cell predictions on Helma: E12 (common-11 .700837, reproduced in N138 `data/e12_check.csv`).
  E14-wcls0 per-direction per-marker values: N136 `BSCCM_n136_per_marker.csv`.

## Figures (one pfig.deliver folder each; paper + slide; Nature register; <= 3 plot panels per slide, use slide_build or
## split into two folders when a figure needs more)
1. `BSCCM_ensemble_size`: does the ensemble need 14 encoders?
   a. per-marker r (mean of directions): single plain models per family (seeds as rings: r50 n048_v9_base, Cytoland n053,
      ConvNeXt-S, -B n103, -L n110/n111/n112 seeds) vs E12 vs E14-wcls0 (CSV) -> bar + rings.
   b. ensemble-size curve from the E12 member pool (members as defined by the N085/N110 scorers; composite members are one
      unit): for k = 1..12, up to 200 random member subsets per k (all subsets when fewer), min8 and mean8 per subset (mean of
      directions); plot median with 25-75 % whiskers (no shaded bands) for min8 and mean8.
   c. member residual-correlation heatmap (residual = prediction - measured on shared labelled cells, per marker, averaged
      over markers and directions), members ordered by family; values in cells.
2. `BSCCM_encoders`: CNN vs ViT and model scale. Sources: N053 (`n053_followup.csv` etc.: SSL ResNet-50, Cytoland ConvNeXtV2,
   DinoBloom-B, DINOv3-B/S), N103/N110/N111/N112 (ConvNeXt S/B/L seeds). Bar + rings per seed (legacy GOAL where that is the
   only metric; state it), stars vs the SSL ResNet-50 reference (pfig.stats_vs_ref; seeds are few, say so), and a per-marker
   heatmap for the families whose runs are on Helma (recompute per-marker r from eval_preds, mean of directions).
3. `BSCCM_training_dynamics`: held-out r per marker after each of the 10 epochs from result.json `log`, for the plain
   families with >= 2 seeds on Helma (e.g. n110/n111/n112 ConvNeXt-L, n103 ConvNeXt-B, n048 ResNet-50): pfig.seed_curves
   (mean + dashed min/max edges), one panel per marker group or 3 key markers (CD19, HLA-DR, CD56) + min8. FIRST verify in
   scripts/train_lf.py that the scored model is the last epoch (no early stopping on the test log) and state it: the
   per-epoch test log is a diagnostic, not model selection.
4. `BSCCM_celltype_within`: draw-0 test cells with cls3 labels (b10 direction only; draw 1 has no gate labels): per-marker E12
   r within lymphocytes, granulocytes, monocytes vs all cells (bars, FOV-bootstrap 95 % CI whiskers, 1,000 resamples of
   fields), and the share of measured and of predicted variance explained by the 3 classes (eta^2) per marker.
5. `BSCCM_uncertainty`: (a) E12 per-marker r with FOV-bootstrap 95 % CIs per direction (1,000 resamples of fields); (b) r per
   field for fields with >= 20 labelled cells (raincloud per marker); (c) mean residual per test slide x marker heatmap
   (slides from targets `slide`/`slide_names`), signed diverging palette.
6. `BSCCM_calibration`: E12 prediction compression: per marker and direction the OLS slope of predicted on measured and the
   ratio sd(pred)/sd(measured) (bars), plus binned calibration curves (mean measured per predicted decile, line + markers) for
   CD16, HLA-DR, CD19.
7. `BSCCM_labels`: (a) per-direction E14-wcls0 r vs number of training labels of that marker in the source draw (N138
   `data/setup.csv` metric train:<marker>), 16 points, Spearman rho with p (pfig.scatter corr="spearman"), log x; (b) the
   N040 label-fraction curve (25/50/100 %, legacy v5 metric, say so) and (c) the N099/N108 pseudo-label student vs control
   (seeds as rings). Find exact source CSVs in those result dirs; if a source does not hold the numbers, drop the panel and
   say why in the handback.

## Rules
- House figure rules: `~/.claude/skills/paper-figures/SKILL.md` (pfig.deliver only; Step-0 design review in the description;
  journal register; captions <= 300 words; stars only on bar/raincloud; correlations print r/rho, p, n). Colours via
  pfig.colors with the N138 project colours file if present.
- Every plotted number comes from a CSV you write to `data/` with a `source` column (file + filter), like N138.
- Scripts in `scripts/` of your out dir, runnable with
  `/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python <script>` from the repo root; outputs to `figures/` and `data/`
  of your out dir. Import N138 helpers from the repo's `figures/current/` (add it to sys.path); do not copy them.
- /home is at its file quota: create as few files as possible (no caches, no per-run temp files in the repo; MPLCONFIGDIR,
  pip, scratch and any temp files go to /tmp/n139_codex only; PYTHONDONTWRITEBYTECODE=1). Re-render in place.
- CPU only, light compute on this login node (bootstraps in numpy, vectorised); nothing over ~10 min; no GPU, no SLURM.
- No git commits, no pushes, no edits outside the out dir. Never print or copy secrets or tokens.
- Handback (HANDBACK.md in the out dir): figure list with lead sentences, every source, commands + exit codes, checks you ran,
  anything dropped and why, and open caveats (E12 vs E14-wcls0, within-draw cell types, test-log diagnostics).


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N139-in-depth-figure-set-helma-ensemble-size. Read-only sources: none.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
