# Outsider (delegate claude run claude-20261208-120528-94f4, model sonnet, 68 s; read GOAL.md + attempts.md only). NOTE: delegate stored the final reply as handback.md (the agent's longer draft was replaced); this is that reply.

I wrote four ideas to `handback.md`, and none of them has been run, so every expected gain is a reasoned estimate. I read only GOAL.md and attempts.md and did two web searches. I did not look at the code, data or other notes, so what the team has or hasn't already tried is inferred from attempts.md.

My starting premise is that the errors shared by every member (CD19, HLA-DR, CD56, CD123) are probably bias from the draw shift and label measurement error. Ensembles don't average that out, so each idea targets bias, not variance.

- **Slide-conditional nuisance heads (module):** per-slide gain, offset and crosstalk heads on a shared trunk, dropped at test. Expected +.002 to +.006. The falsifier is one ConvNeXt-S, both directions, about 1 GPU-h.
- **Physics-based augmentation plus slide-held-out invariance (module):** simulate illumination, exposure and focus shifts, treat source slides as pseudo-domains, and select checkpoints on leave-one-slide-out. Expected +.003 to +.008. The first falsifier costs 0 GPU-h: check whether within-source slide-out score tracks cross-draw score.
- **Joint marker decoder with a learned prior from external CITE-seq or flow data (paradigm, bold):** the image encoder predicts a cell-state latent and a frozen decoder produces the 11 markers. Expected +.005 to +.015, with the highest ceiling and the highest risk. The falsifier is an MLP denoiser over existing out-of-fold predictions, 0 to 1 GPU-h.
- **Dense fluorescence auxiliary target (module):** predict the per-cell fluorescence image, then pool to the scalar label. Expected +.001 to +.004, low confidence, lowest priority.

I did not verify that CITE-seq or flow data exist for all 11 markers, or that the pipeline stores per-cell fluorescence crops. For the web background I cited the BSCCM paper (arXiv 2402.06191) and a secondary paper's marker list; I saw that list only in a search summary and did not open the PDF.

My suggested order is the two 0-GPU-h checks first, then the slide-conditional heads, then the prior-based decoder. I would also stop spending on ensemble members, since the N111/N112 gains are about 1.7x noise, which doesn't clear the .7021 bar.

**Files:**
- `/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N113-review-common-11-goal-after-6-flat-attem/agents/outsider_run/handback.md`
