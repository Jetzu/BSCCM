# Task (write ONLY into your --out dir: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/): registered tight-aperture marker labels for BSCCM (N118)
Read first: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/N118-lf-fluorescence-registration-audit-regis.md (Plan = pre-registration; follow it), /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N074-dense-privileged-supervision-auxiliary-d/agents_redteam.md (offset
measurement), /home/hpc/v181bb/v181bb10/BSCCM/scripts/make_targets.py, make_targets_v4.py, make_targets_v5.py (current label pipeline),
/home/hpc/v181bb/v181bb10/BSCCM/bsccm/dense_aux.py (fluorescence crop conventions: native pack channel order is REVERSED vs CHANNELS).
Data (read-only, /hnvme/workspace/v181bb10-bsccm): pack/fluor.npy (412941, 6, 128, 128) uint16 fluorescence crops (mmap!); pack/dpc.npy
(412941, 128, 128) f32 qDPC phase; bsccm_index.parquet (data_path = slide, antibodies, batch, fov, positions); bsccm_sm.parquet (authors' per-cell
values: Fluor_<ch>_total_raw, _background, _background_lowess, _shading_corrected, *_single_antibody_model_unmixed, *_full_model_unmixed);
targets_v5cx_v10.npz (Y, mask, names, split, batch, fov, slide, hist_row). Frozen ensemble predictions for QC (b): use
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/n113_diag.py as the loader of the all-19 test predictions (GOAL cells = split 2).
Deliver: (1) n118_register.py: per (slide, channel) shift (dy, dx) with bootstrap CI, from bright positive cells; (2) n118_extract.py:
registered mask labels for a list of rows (chunked, resumable, multiprocessing; must run on 48 CPU cores over all 412,941 cells later);
(3) n118_qc.py: the pre-registered QC (a)(b)(c) + reliability and separation reports, writing csv; (4) run steps 1-3 yourself on a SAMPLE
only (<= 4,000 cells per slide for registration; all GOAL-cell rows of CD19, CD56, HLA-DR, CD3 single slides + 'all' slides for QC) and report
the numbers; (5) README.md with commands and caveats. CPU only, no GPU. Python: /home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python.
Put the full answer (numbers, file list) in your FINAL MESSAGE as well (file writes failed once before).
SCRATCH RULE: scratch, caches, temp arrays -> /tmp/n118_<run>, never into home or the repo outside your out dir; keep outputs < 200 MB.


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex. Read-only sources: /home/hpc/v181bb/v181bb10/BSCCM, /hnvme/workspace/v181bb10-bsccm.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
