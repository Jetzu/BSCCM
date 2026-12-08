# Task (read-only red-team; write ONLY into your --out dir): diagnosis red-team for a stalled ML project review
Project: BSCCM label-free -> 11 surface markers, cross-blood-draw Pearson GOAL (see /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/GOAL.md).
Claim (Claude's diagnosis, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/diagnosis.md): the bottleneck is a SHARED BIAS under the draw shift on dim markers (CD19/HLA-DR/CD56/
CD123, b01 grp:CD45), not member variance; plus the acceptance rule (absolute bar best+2 x seed noise) vs a resolvable paired change.
Evidence: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/attempts.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/diagnosis.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/n113_per_target.csv, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/n113_diag.py, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/n113_boot_all19_vs_E8.csv, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/KNOWLEDGE.md
(K028, K043, K047, K048), /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N106-*/, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N109-*/.
Do not fix anything. Questions: what simpler explanation fits the attempts equally well? Where would the ceilings/oracles cited mislead
(e.g. the 'b01 = b10 per target' .7195 number, the both-draw reference)? Is the paired bootstrap in n113_diag.py valid (fields as
units, independent streams per direction, members selected on test)? Are the scale labels in attempts.md honest? Reproduce any number
you challenge (CPU only; python at /home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python). NOTHING BREAKS is a valid answer.
Output: handback.md (<= 2k tokens) with graded findings (severity, evidence, reproduction command).
SCRATCH RULE: any scratch, pip, venv or cache goes to /tmp/<your-run>, never into the repo or home.


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/codex/redteam. Read-only sources: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research, /hnvme/workspace/v181bb10-bsccm.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
