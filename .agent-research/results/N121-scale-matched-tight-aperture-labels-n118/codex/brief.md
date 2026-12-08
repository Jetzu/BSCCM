# Task (write ONLY into your --out dir: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/): scale-matched tight-aperture marker labels for BSCCM (N121)
Read first: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/N121-scale-matched-tight-aperture-labels-n118.md (Plan =
pre-registration; follow it exactly) and N118 (/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/N118-lf-fluorescence-registration-audit-regis.md,
Outcome). Your earlier N118 code is in /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/ (n118_register.py, n118_extract.py, n118_qc.py, README.md, registration.csv,
calibration_rows.npy, sample/). Reviewers found (and Claude reproduced) a unit bug: integrate() returns aperture SUMS (~3,000-3,800 px),
but the v10 cofactors (500/150), the fixed autofluorescence L1 weight (1) and the authors' penalty regime are defined for per-pixel-mean
values over the 128-px inscribed circle -> every cell in the asinh log regime, L1 penalty ~1e-5 of the signal.
Do: (1) copy the three scripts to n121_*.py in your out dir; the ONLY method change: divide full and both halves by the inscribed-circle
area pi*64^2 immediately after integration (one named constant), so spectra, L1 weights, floors and cofactors act in per-pixel-mean
units; reuse registration.csv and calibration_rows.npy from N118 (do not re-register). (2) Unit checks: per marker and draw, fraction of
GOAL cells with |x / cofactor| < 1 (new vs v10 labels) and, for bright released-positive cells, the ratio of the new registered full
value (before asinh) to the authors' Fluor_<ch>_shading_corrected-minus-background and *_unmixed columns (quantiles). (3) Run the SAMPLE
(same rows as N118: calibration cohort + the 18,920 GOAL rows) and the QC: PRIMARY model-free (a) between-FOV share <= v10's,
(b) within-predicted-lymphocyte separation AUROC >= v10's - .02, (c) split-half Spearman-Brown reliability >= .80, for CD19, CD56, HLA-DR,
CD3 in both draws, verdict = >= 3 markers passing in BOTH draws; SECONDARY pooled and within-FOV Pearson AND Spearman of the frozen all-19
ensemble (N113 loader) with v10 / registered / sign-reversed labels. Write qc csvs + labels.npz to sample/. (4) Write n121_full.sbatch
for the full 412,941-row extraction: SLURM partition preempt_cpu, 1 node, -c 48 (state why in a comment), --time 06:00:00, output to
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/full/, resumable (your chunk manifest), wrapped exactly like:
  exec ~/.claude/skills/work-log/bin/preempt-run.sh -- <python> -B n121_extract.py --all ...
Do NOT submit it. (5) README.md with commands, numbers, caveats. CPU only (48 cores on this host), no GPU, no SLURM submission.
Python: /home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python. Put the full answer (numbers, verdict, file list) in your FINAL
MESSAGE as well. Delete your pixel-shard cache (sample/chunks/*.npz) after QC; keep the manifest.
SCRATCH RULE: scratch, caches, temp arrays -> /tmp/n121_<run>, never into home or the repo outside your out dir; outputs < 100 MB.


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex. Read-only sources: none.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
