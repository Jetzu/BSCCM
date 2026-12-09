# N129 · SSL corpus diversification member: ConvNeXt-B SSL on source draw + S-BIAD505 + S-BIAD452 + Cleanet label-free crops, kept only if residual r vs E14 < .85

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: module
project: BSCCM

## Goal
Build a genuinely decorrelated label-free SSL backbone (residual r vs E14-wcls0 < 0.85) by pretraining ConvNeXt-B SIGReg jointly on BSCCM source-draw LED+phase cells AND external multi-instrument label-free WBC corpora (S-BIAD452 ImageStream BF/SSC + Cleanet A8 LightLoss/FSC/SSC + S-BIAD505 Zeiss CD7 Brightfield/Oblique/PGC), strictly excluding the held-out BSCCM blood draw.

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 (portfolio item from N125 review; module) before any N129 SSL code or GPU job.

### Hypothesis & Mechanism
- Every prior BSCCM ensemble member shares errors (pairwise residual r median .90-.94, K049) because every SSL encoder saw only ONE BSCCM blood draw and ONE microscope.
- Only representation changes from in-domain SSL scaling moved the ensemble record (N085, N103, N110 B400).
- Pretraining a ConvNeXt-B SIGReg encoder jointly on BSCCM source-draw cells (inductive: `--exclude-batch 0` for b10, `--exclude-batch 1` for b01) PLUS external label-free WBC images across 3 distinct microscopes (~274k S-BIAD452 BF1/BF2/SSC + ~49k Cleanet A8 LightLoss/FSC/SSC + ~14k S-BIAD505 Zeiss CD7 Bright/Oblique/PGC = ~337k external LF WBCs) via per-corpus 3-channel patchify stems feeding the EXACT SAME shared ConvNeXt-B trunk (`stem[1]` + `stages` + `norm_pre` + `head`) and shared SIGReg projector forces instrument- and donor-invariant cellular morphology representations.
- External crops contain ONLY pure label-free channels (fluorescence frames strictly excluded during packing).

### Training & Evaluation
1. **SSL pretraining (`scripts/train_ssl_lf.py --ext-ssl`):**
   - Arch: `convnext_base`, SIGReg (`arm=aug`, `views=2`, `lam=0.05`, `proj_dim=256`, `lr=2e-3`, `epochs=200`, `bs=512` BSCCM + `ext_bs=256` external per step, `ext_w=0.5`, round-robin across S-BIAD452 / Cleanet A8 / S-BIAD505).
   - Two encoders: `n129_ssl_cnxb_mc200_ex0` (excludes draw 0 -> for b10) and `n129_ssl_cnxb_mc200_ex1` (excludes draw 1 -> for b01).
   - Exported `encoder_final.pt` is standard 48-channel `convnext_base` (`strict=True` compatible with `scripts/train_lf.py`).
2. **Fine-tuning (`scripts/train_lf.py`, plain MSE shared latent, `--w-cls 0` on b01 per K056):**
   - Fine-tune `n129_cnxb_mc200_plain_s0_{b10,b01}` (seed 0, 10 ep, lr 5e-4, bs 256, plain linear head).
   - Paired control (existing): `n103_cnxb_plain_s0_{b10}` + `n130_n103_cnxb_plain_s0_wcls0_b01` (same arch & 200-ep SSL length, BSCCM-only SSL).
3. **Pre-registered Verdict Rules:**
   - **Decorrelation gate (from review N125):** median pairwise residual r vs E14-wcls0 members < 0.85 (or lower than the lowest existing ConvNeXt member) -> keep as ensemble member.
   - **PRIMARY:** Single-model `min8 > 0.411` (GOAL.md bar) AND beats BSCCM-only 200-ep control `n103_cnxb_plain_s0` on `mean8` (`> +0.005`), OR ensemble `E14-wcls0 + N129` beats `E14-wcls0` on `min8` (`> 0.411`) and `mean8` (`> 0.678`).
   - **Kill:** residual r vs E14-wcls0 >= 0.88 AND single `mean8 <= control mean8`.
   - **Compute:** 2 SSL runs (~16 GPU-h on 2 H100s in parallel, 1 dc-hwai node) + 2 fine-tunes (~1 GPU-h).
   - **Novelty:** Multi-instrument label-free WBC SIGReg SSL across 4 optical modalities (LED-array microscopy, ImageStream IFC, spectral imaging cytometry, Zeiss CD7 phase-gradient microscopy).

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N129 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N129 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N129-slug/ + external absolute paths -->

## Next
