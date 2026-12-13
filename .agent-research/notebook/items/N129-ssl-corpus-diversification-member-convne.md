# N129 · SSL corpus diversification member: ConvNeXt-B SSL on source draw + S-BIAD505 + S-BIAD452 + Cleanet label-free crops, kept only if residual r vs E14 < .85

type: exp · date: 2026-12-09 · status: open
goal_effect: flat · scale: module · value: 0.3911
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
- Packed S-BIAD505 Zeiss CD7 brightfield/oblique/PGC pure label-free crops via [BSCCM_pack_sbiad505_cc.py](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N129-ssl-corpus-diversification-member-convne/BSCCM_pack_sbiad505_cc.py) alongside S-BIAD452 and Cleanet A8 label-free crops.
- Pretrained inductive multi-corpus SIGReg encoders excluding held-out draw (`n129_ssl_cnxb_mc200_ex{0,1}` at 200 epochs and `n129_ssl_cnxl_mc150_ex{0,1}` at 150 epochs) and fine-tuned across both directions (`plain` seed 0 + `N137-A` reg seeds s0–s2 / s0–s1) with `--w-cls 0` on `b01`.

## Evidence
- **SLURM jobs (all `COMPLETED`, exit `0:0`):** `15987565` / `15996329` (`BSCCM_N129_sslr`, `04:25:17`), `15996330` (`BSCCM_N129_ft01`, `00:19:17`), `15996792` (`BSCCM_N129_ft10b`, `00:30:00`), `16000810` (`BSCCM_N129_ft10l`, `00:35:47`).
- **Pre-registered decorrelation gate (FAIL / KILL):** Every `N129` model has residual error correlation `resid_E14 = 0.9443–0.9760` vs `E14-wcls0`, failing `< 0.85` keep gate and exceeding `>= 0.88` kill bar (`BSCCM_n129_scores.csv`).
- **Continuous alignment (`BSCCM_n129_scores.csv`):**
  - Matched 200-ep plain control (`n103_cnxb_plain_s0`): `min8 0.3648, mean8 0.6541`.
  - `n129b_plain_s0`: `min8 0.3975` (`+0.0327` vs 200-ep ctrl), `mean8 0.6649` (`+0.0108`), `GOAL 0.6938`, `CD123 0.6512`, `resid_E14 0.9443`.
  - `n129b_reg` (3 seeds `s0-s2`): `min8 = 0.3773, 0.3915, 0.4045` (3-seed mean `0.3911`, `ens3 0.3981, mean8 0.6661, GOAL 0.6959`) vs `n137a_reg` (3s mean `0.4072`, `ens3 0.4147`).
  - `n129l_plain_s0`: `min8 0.3912, mean8 0.6610, bal_z 0.6800`; `n129l_reg` (`s0-s1`): `min8 = 0.4024, 0.4019` (`ens2 0.4078`), `n129_ens5_reg`: `min8 0.4069, mean8 0.6676, resid_E14 0.9760`.
  - Ensembles: `E14-wcls0 + n129` `min8 0.3970, mean8 0.6776, GOAL 0.7077` (fails `> 0.411` & `> 0.678`); `Plain-5 + n129` `min8 0.4227, mean8 0.6794`; `Plain-5 + n137a + n129` `min8 0.4237, mean8 0.6797, GOAL 0.7073, macro_prauc 0.6880`.
- Comparison plot: `.agent-research/plots/min8_2026-12-13_0924.png`.

## Outcome
- Verdict: **FLAT** on `GOAL.md min8` (`n129b_reg` 3-seed mean `0.3911` vs `0.4128` record; single & `E14-wcls0 + n129` fail `> 0.411` and `< 0.85` decorrelation gate), though multi-corpus SSL outperforms matched 200-ep BSCCM-only plain control (`min8 +0.0327, mean8 +0.0108`) and adds slight ensemble lift (`Plain-5+n137a+n129 min8 0.4237`).

## Outputs
- `.agent-research/results/N129-ssl-corpus-diversification-member-convne/BSCCM_n129_{scores,per_marker,plot}.csv`
- `.agent-research/results/N129-ssl-corpus-diversification-member-convne/BSCCM_{score_n129,make_n129_fig}_cc.py`
- `.agent-research/plots/min8_2026-12-13_0924.png`
- `/p/home/jusers/gerstung1/jureca/BSCCM_figures/BSCCM_N129_multicorpus_ssl/`

## Next
- Closed cleanly. No further multi-corpus unsupervised SSL expansion planned.
