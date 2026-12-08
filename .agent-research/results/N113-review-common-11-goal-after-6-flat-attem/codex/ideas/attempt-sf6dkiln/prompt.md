# Task (read-only research; write ONLY into your --out dir): idea-writer for a stalled ML project review
Project: BSCCM - predict 11 surface-marker fluorescence labels per white blood cell from label-free multi-LED microscope images
(brightfield/DPC/darkfield channels), trained on one blood draw and tested on the other (two draws, no donor IDs), metric = mean
Pearson r over 11 targets, averaged over both directions (b10 = train draw 1 test draw 0; b01 the reverse).
Read: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/GOAL.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/attempts.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/declined.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/diagnosis.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/KNOWLEDGE.md (Headline + K entries cited),
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/n113_per_target.csv. Code for context: /home/hpc/v181bb/v181bb10/BSCCM/scripts/train_lf.py, scripts/train_ssl_lf.py.
Question: give >= 5 concrete ideas that could move the GOAL by >= +.005 under the inductive constraint, >= 2 of which CONTRADICT how
the project works now (the shared assumption is in attempts.md). Respect declined.md (do not re-propose refuted directions).
For each idea: mechanism; why it moves the DIAGNOSED bottleneck (shared bias on CD19/HLA-DR/CD56/CD123 and the b01 direction);
expected gain with reasoning; cheapest falsifier with its GPU-h (1 H100 ~ ConvNeXt-S fine-tune 15-35 min per direction); build cost;
scale label (knob = number in current design; module = new component/input/data/loss; paradigm = different method family/training signal).
Every number you cite must carry its source file. Output: put the ENTIRE ranked answer (<= 2k tokens, all ideas with every field) in your FINAL MESSAGE; file writes failed in the previous attempt, so do not rely on writing handback.md.
SCRATCH RULE: any scratch, pip, venv or cache goes to /tmp/<your-run>, never into the repo or home.


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/codex/ideas. Read-only sources: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research, /home/hpc/v181bb/v181bb10/BSCCM/scripts.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
