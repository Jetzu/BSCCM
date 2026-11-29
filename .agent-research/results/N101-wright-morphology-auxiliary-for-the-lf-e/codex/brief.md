ROLE: writer. Write ONLY into /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex/ (scripts + a README.md of what you did and found). Scratch /tmp/n101_codex. No job submission.
TASK (N101 step 1 falsifier, pre-registered in /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/N101-wright-morphology-auxiliary-for-the-lf-e.md, read its Plan): BSCCM has ~15.7k
Wright-stained ("Giemsa", GS) cells (targets file /hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz: hist_row >= 0) with a
registered label-free (LF) image and a Wright RGB image of the same cell. Find where the Wright crops live (see /home/hpc/v181bb/v181bb10/BSCCM/README.md,
/home/hpc/v181bb/v181bb10/BSCCM/bsccm/*.py, /home/hpc/v181bb/v181bb10/BSCCM/scripts/*gs*/*giemsa*, /hnvme/workspace/v181bb10-bsccm/pack/). (a) Compute per-cell continuous Wright descriptors:
nucleus area, nucleus/cell area ratio, nuclear solidity (lobulation), cytoplasm granularity (texture energy) - simple, documented
segmentation (e.g. colour deconvolution / thresholding), with a small montage PNG of segmentations for blinded inspection.
(b) Get frozen LF features for the same cells (the n051_v10_base encoders, /home/hpc/v181bb/v181bb10/BSCCM/scripts/train_lf.py --dump-features needs a GPU job:
instead write the extraction script + an sbatch for 1 GPU that I will submit; or use an existing features file if GS cells are in one).
(c) Analysis script: ridge from LF features to each descriptor, FOV-grouped 5-fold CV, true pairs vs LF features shuffled WITHIN field
(20 shuffles), report CV r per descriptor; decision rule from the item (continue if true - shuffle >= .10 on >= 2 descriptors).
Keep it inductive (source draw only per direction is not required for this falsifier; it uses no marker labels). Report numbers only if
you could run them; otherwise deliver runnable scripts. Codex env: apptainer exec -B /hnvme,/home/hpc /hnvme/workspace/v181bb10-bsccm/env/bsccm.sif python3 -I.
