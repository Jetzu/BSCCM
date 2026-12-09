# N131 · Shared LF-marker latent: image encoder and a masked marker autoencoder (trained on Cleanet + S-BIAD452 jointly measured cells + BSCCM labels) meet in one latent; all markers decoded from it

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: paradigm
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N131 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N131 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N131-slug/ + external absolute paths -->

## Next
