ROLE: writer. Implement N101 step 2 (pre-registered in /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/N101-wright-morphology-auxiliary-for-the-lf-e.md, read STEP 2) as a minimal,
default-off change to /home/hpc/v181bb/v181bb10/BSCCM/scripts/train_lf.py. Write your patch as a diff + a short README into .agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex/step2/ and APPLY it to a copy
.agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex/step2/train_lf.py (do NOT edit the repo file; Claude integrates after red-team). Scratch /tmp/n101_codex2. No job submission.
Spec: --morph-aux PATH (npz with G, Z [n x 4] standardised descriptors, names) and --morph-w FLOAT (default 0 = off, add both to
_NEW_DEFAULTS so archived configs/resume fingerprints are unchanged). Build PATH with a script n101_make_aux.py from
.agent-research/results/N101-wright-morphology-auxiliary-for-the-lf-e/codex/n101_descriptors.csv: log for nucleus_area_um2 and cyto_texture_energy, z-score per descriptor using ONLY the training draw's
GS cells for each protocol (so write two files, aux_b1to0.npz with draw-1 GS cells, aux_b0to1.npz with draw-0 GS cells); NaN stays NaN
(masked). In train_lf.py: the aux rows are the training draw's Wright-paired cells (hist_row >= 0, batch == training draw); they must
NOT enter the marker loss, the class CE, the evaluation rows, or any statistic computed from tr; draw them in a separate small loader
(e.g. one aux batch of 64 per training step, cycling), forward through the same encoder (same prep/augmentation as training cells),
head = nn.Linear(feature_dim, 4) stored in the model dict, loss = masked MSE averaged over present descriptors, total += morph_w *
aux. Assert the aux file's G are all GS cells of the training draw and none is in ev. Include the aux identity (sha256) in the cfg
when on. Keep every other code path byte-identical in behaviour. Add a CPU-free sanity: a tiny unit test in step2/ that builds the
aux arrays and checks row selection and masking logic without training. Report exactly what changed.
