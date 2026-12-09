# N131 · Shared LF-marker latent: image encoder and a masked marker autoencoder (trained on Cleanet + S-BIAD452 jointly measured cells + BSCCM labels) meet in one latent; all markers decoded from it

type: exp · date: 2026-12-09 · status: done
goal_effect: worse · scale: paradigm · value: 0.0732
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 09:46 CET before any N131 code or job (user goal 2026-12-09: every marker r >= .80 'decoded from the
shared latent space for a label-free image'; N127: co-expression structure learned on external jointly measured cells transfers to BSCCM in
both draws; K038/N054 caveat: a BSCCM-only shared space gave no cross-draw gain).
Model: (1) marker autoencoder h: masked marker vector -> z (dim 32) -> g: z -> 8 single markers (+ the 3 BSCCM pooled groups via a linear
read-out of g's outputs). Pretrained as a masked autoencoder (random 1..k of the measured markers hidden, reconstruct all measured) on
Cleanet HD PBMC + HD BM 1/2 unmixed values (7/8 markers; live CD45+), S-BIAD452 IDEAS/image-derived values (CD14, CD19, CD3, CD45, CD56; all
5 donors-samples) and BSCCM SOURCE-draw labels (single slides: 1 marker; 'all' slide: pooled groups), with per-dataset per-marker affine
calibration (learned scale + offset; BSCCM fixed to identity) so units need not match. Inductive: no test-draw cell is used.
(2) image encoder f = ConvNeXt-B from the N110 B400 SSL encoder of the direction (ex0 for b10, ex1 for b01) -> z_img (dim 32).
Fine-tune (N110 cnxb4 plain recipe: 10 epochs, lr .0005, bs 256, seed 0, w_cls 0 per N130): loss = MSE(g(z_img), measured BSCCM labels)
+ lambda_a * ||z_img - stopgrad(h(y_measured))||^2 (lambda_a .5, only where h has >= 1 measured input) ; g frozen for the first 2 epochs,
then trained at lr x .1 jointly. Prediction: g(f(x)) for every marker (one latent -> all markers).
Control (paired, already run): n110_cnxb4_plain_s0_b10 / n130_n110_cnxb4_plain_s0_wcls0_b01 (same encoder, recipe, seed; ordinary heads).
PRIMARY (single model, new GOAL metric, mean of directions): mean8(shared) - mean8(control) > +.01 AND HLA-DR(shared) - HLA-DR(control)
> +.02 in BOTH directions. Kill: mean8 delta <= 0.
Secondary: min8; per-marker deltas; E14-wcls0 + shared member (min8, mean8, legacy GOAL); the latent's held-out reconstruction r on Cleanet
HD BM 2 (not used for the AE? -> if used, report in-sample) ; ablations only if PRIMARY passes (no external data; no alignment term).
Compute: AE pretraining CPU/1 GPU < 1 h; 2 fine-tunes x ~0.5 GPU-h.

## Changes
IMPLEMENTATION DECISIONS (2026-12-09, written BEFORE the AE training and BEFORE any fine-tune job; PRIMARY, kill rule, arms, recipe and
hyperparameters unchanged):
- Code: bsccm/shared_latent.py (MarkerEncoder h, MarkerDecoder g + linear group read-out, hide_mask, SharedHead); scripts/train_lf.py
  --shared-latent AE.pt --align-w .5 --latent-dim 32 --g-freeze-epochs 2 --g-lr-mult .1 (defaults = off; refuses every non-plain option incl.
  N128 --decomp-sources; AE must have been trained on this run's source draw). AE: results/N131-*/BSCCM_ae_cc.py -> runs/n131_ae_{b10,b01}/ae.pt.
- Ambiguity 1 (resolved by the coordinator): Cleanet 'HD BM 2.fcs' is HELD OUT of the AE (no statistics, no training); the AE is trained on
  HD PBMC + HD BM 1 only; reported: per-marker leave-one-marker-out reconstruction r on HD BM 2 (other 6 Cleanet markers visible).
- Ambiguity 2: one AE PER DIRECTION (BSCCM labels of that direction's source draw only: ae_b10 = draw 1, ae_b01 = draw 0); Cleanet and
  S-BIAD452 identical in both.
- Ambiguity 3 (w_cls): the plan's 'w_cls 0 per N130' is read as the paired controls' value: commands are the controls' result.json args +
  the N131 options, i.e. b10 w_cls .5 (n110_cnxb4_plain_s0_b10), b01 w_cls 0 (n130 control). The c3/c10 auxiliary heads stay on the pooled features (not predictions).
- Ambiguity 4: architecture not specified in the plan: h = MLP(24 -> 256 -> 256 -> 32) on 12 inputs (8 singles + 4 pooled groups,
  value + presence), g = MLP(32 -> 256 -> 256 -> 8) + Linear(8 -> 4) pooled-group read-out (all 4 BSCCM groups; grp:CD123/HLA-DR/CD14 has
  labels only in draw 0); image side z_img = Linear(1024 -> 32); autofl (not a marker; a trainer target) = a further Linear(8 -> 1) read-out
  of g's outputs, so EVERY output passes through g. Alignment = mean over the 32 latent dims of the squared difference.
- Ambiguity 5: units: Cleanet asinh(x/150) (N127) on live CD45+ (N127 valley gate, per file), z-scored on the two training files; S-BIAD452
  = the N128 pack's image-derived per-run z-scored labels (labels.npz, read-only; 'IDEAS/image-derived' -> image-derived); affine init by
  moment matching to the BSCCM source-draw labels. AE optimisation: AdamW lr 1e-3 one-cycle, 15k steps, 512 cells per dataset per step, seed 0.
- 'g frozen 2 epochs' covers g AND the AE-pretrained group read-out (the AE decoder); zproj and the new autofl read-out train at full lr
  from the start. The frozen AE encoder h is not part of the model state; its sha256 is pinned in the checkpoint cfg.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
AE (CPU, login node, 2026-12-09, `python3 -I BSCCM_ae_cc.py b10|b01`, 140 s each; logs/n131_ae_{b10,b01}.log; runs/n131_ae_{b10,b01}/ae.pt + ae_meta.json):
cells BSCCM source draw 228,251 (b10, draw 1) / 121,623 (b01, draw 0); Cleanet train 397,645 (HD PBMC 357,647 + HD BM 1 39,998 live CD45+;
the N127 valley gate keeps only 11 % of BM 1 events); S-BIAD452 274,050; held-out Cleanet HD BM 2 147,893 live CD45+ (of 741,212).
HELD-OUT reconstruction r on Cleanet HD BM 2 (leave-one-marker-out, other 6 Cleanet markers visible), ae_b10 / ae_b01
(results/N131-shared-lf-marker-latent-image-encoder-an/n131_ae_eval_b10.csv, n131_ae_eval_b01.csv): CD45 .439/.451, CD123 .312/.299,
CD19 .481/.480, CD56 .581/.577, CD14 .669/.648, HLA-DR .722/.727, CD3 .622/.605 (CD16 absent in Cleanet). In-sample Cleanet .61-.81,
S-BIAD452 .69-.95, BSCCM 'all'-slide pooled groups .80-.89 (grp:CD123/HLA-DR/CD14 .515, draw 0 only). Latent sd on BSCCM cells .59.
CPU dry run of the trainer path (resnet18, 512 cells, 1 epoch, g frozen): training step with the alignment term ran; g bit-identical to
the AE after the frozen epoch; guards refuse --align-w without --shared-latent, --protocol fov, and a draw-1 AE on a b0to1 run.
TESTS: tests/test_shared_latent.py 6/6 pass (`python3 -I -m pytest -q tests/`: 35 passed, 3 failed = tests/test_phys_aug.py
consistency/cfg/prep tests, which fail identically on the HEAD train_lf.py (stale since N119: SimpleNamespace lacks 'rnc', '_run_args', 'DEVICE')).
JOB 15984962 (dc-hwai, 1 node, 25:36, exit 0; logs/n131_shared_15984962.out; commands results/N131-*/jobs.txt): runs/n131_shared_s0_b10,
runs/n131_shared_s0_b01 (control args + --shared-latent runs/n131_ae_<dir>/ae.pt --align-w .5 --latent-dim 32 --g-freeze-epochs 2 --g-lr-mult .1)
and runs/n131_resumecheck_b10 (control ckpt + control args with all-default new options: 'resumed 10', strict load, final metrics == control's).
Alignment loss per epoch 1.02 -> .69 (b10) / 1.02 -> .69 (b01) (latent sd of h on BSCCM cells .59): the image never reaches the AE latent.
RESULT (results/N131-shared-lf-marker-latent-image-encoder-an/n131_per_marker.csv, n131_scores.csv; `python3 -I BSCCM_score_cc.py`),
per-marker r mean of b10/b01, shared vs control: CD45 .716/.769, CD123 .244/.641, CD19 .073/.384, CD56 .396/.517, CD14 .790/.835,
CD16 .871/.902, HLA-DR .371/.459, CD3 .749/.783. mean8 .5261 vs .6613 (delta -.1352); HLA-DR delta b10 -.0533, b01 -.1225; min8 .0732 vs
.3836; legacy GOAL .5787 vs .6900. Ensemble: E14-wcls0 min8 .3908 / mean8 .6766 / GOAL .70703 (reproduces N130); + shared as 15th member
min8 .3866 / mean8 .6763 / GOAL .70662 (3/8 >= .80: CD3 .8003).

## Outcome
<!-- on close: bin/effect.sh N131 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N131 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->
KILL on the pre-registered rule: mean8 delta -.135 <= 0 (HLA-DR -.05/-.12, both below the +.02 gate). Decoding every marker through a
32-d latent and an AE decoder pretrained on external jointly measured cells costs every marker in both directions, worst where the
external/BSCCM-only information is weak (CD19 .38 -> .07, CD123 .64 -> .24); the image features do not reach the marker latent (alignment
MSE .69 at the end vs latent variance ~.35). As an extra E14-wcls0 member it is flat-to-worse (min8 .3866 vs .3908). The AE itself
transfers poorly within Cleanet (held-out HD BM 2 leave-one-marker-out r .30-.73). effect value = min8 of the shared single model (.0732),
the new-metric value of the arm under test (the ensemble number .3866 is reported above).
Ablations (no external data / no alignment) not run: pre-registered only if PRIMARY passes.

## Outputs
<!-- files in .agent-research/results/N131-slug/ + external absolute paths -->
- results/N131-shared-lf-marker-latent-image-encoder-an/: BSCCM_ae_cc.py, BSCCM_score_cc.py, jobs.txt, cmds.txt, resumecheck_cmd.txt,
  n131_ae_eval_{b10,b01}.csv, n131_per_marker.csv, n131_scores.csv, n131_plot.csv
- plot: .agent-research/plots/per-marker-r_2026-12-09_1035.png (per-marker r, shared vs control, noise .0175)
- code: bsccm/shared_latent.py, scripts/train_lf.py (--shared-latent ...), tests/test_shared_latent.py
- /p/scratch/hai_1421/bsccm/runs/n131_ae_{b10,b01}/ (ae.pt, ae_meta.json), runs/n131_shared_s0_{b10,b01}/, runs/n131_resumecheck_b10/

## Next
