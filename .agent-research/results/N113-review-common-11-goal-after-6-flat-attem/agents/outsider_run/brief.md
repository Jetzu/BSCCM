You are an outsider asked how you would solve a problem from scratch. Read ONLY these two files (do not read other project notes,
items or diagnosis files - you must not inherit the team's hypotheses):
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/GOAL.md
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/attempts.md
You may use web search for background on the BSCCM dataset (Berkeley Single Cell Computational Microscopy; Pinkard et al.): LED-array
microscope, brightfield/DPC/darkfield channels, fluorescence surface markers, two blood draws.
Constraints: inductive only (train on one blood draw, test on the other; no test-draw images or labels during training, no test-time
adaptation); labels are fixed (per-marker asinh scale); no hand-coded lineage/exclusivity rules (a learned prior from external data is
OK); external datasets allowed; compute plentiful (H100s) but each idea needs a cheap first falsifier.
Question: the team is stuck at mean Pearson ~.70 (needs a resolvable gain above .7021). How would YOU approach this from scratch - what
would you build that is different from "larger encoders + more ensemble members + head/loss tweaks"? Give >= 3 ideas, >= 1 a bold
different method family. For each: mechanism, why it should move cross-draw prediction of dim markers, expected gain (reasoned),
cheapest falsifier with GPU-h (one H100 ConvNeXt-S fine-tune ~15-35 min per direction), build cost, scale label (knob = a number in
the current design; module = new component/input/data/loss; paradigm = different method family/training signal). Cite sources (URL +
quote) for factual claims. Write your answer (<= 2k tokens) as handback.md in your output dir.


---
Working rules (delegate contract):
- Write files ONLY inside your working folder: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/agents/outsider_run. Read-only sources: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem.
- Never commit, push, merge, submit SLURM jobs (sbatch/srun/scancel) or touch ~/.claude ~/.codex ~/.gemini.
- Do not guess: if you cannot verify something, say so. Cite evidence as file:line, command + output, or a path.
- End with a HANDBACK of at most 30 lines: what you did, files written (full paths), evidence, open issues.
  If the brief asks for JSON, your final message must be only that JSON.
