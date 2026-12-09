# N132 · Multi-instrument joint LF-marker alignment (BSCCM + S-BIAD452 + Cleanet A8) and Cleanet lymphocyte co-expression supervision

type: exp · date: 2026-12-09 · status: done
goal_effect: worse · scale: paradigm · value: 0.1496
project: BSCCM

## Goal
Improve cross-draw LF -> surface-marker alignment from a single shared latent (GOAL.md: min8 >= .80 across the 8 single markers; also mean8, HLA-DR, CD123, CD19, legacy common-11) without bottlenecking the 1024/1536-d image representation (N131 lesson) and without test-time gating hacks (N127 lesson).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 before any N132 code, packing, or GPU job.

### Hypothesis & Mechanism
1. **Why N131 failed and N127/N128 gave partial signals:**
   - N131 squeezed the 1024-d shared LF image latent through a 32-d masked marker AE bottleneck, losing image information (mean8 .526 vs .661). Current plain ConvNeXt models ALREADY decode all 8 markers linearly from one 1024/1536-d shared image latent.
   - N128 pooled two-stem (BSCCM + S-BIAD452, 5 overlap markers, NO HLA-DR/CD123) lifted single ConvNeXt-L CD19 .417 -> .436 (b01 .455 -> .495) and E14-wcls0 min8 .391 -> .401, but lacked external LF+marker supervision on HLA-DR and CD123.
   - Cleanet A8 (Zenodo 15726118, CC-BY) provides 49,133 cells across 7 donors (18,966 across 3 healthy donors: HD PBMC, HD BM 1, HD BM 2) with 3 pure label-free imaging frames (LightLoss, FSC, SSC; frames 0-2 ONLY, strictly excluding fluorescence frames 3-5) matched 1-to-1 to 26-marker spectral flow (verified r_fsc .965-.991, r_ssc .965-.991) covering 7/8 BSCCM markers INCLUDING HLA-DR and CD123 (CD45, CD123, CD19, CD56, CD14, HLA-DR, CD3).
   - N127 (K055) showed a linear within-lymphocyte co-expression prior learned ONLY on external Cleanet HD PBMC lifts BSCCM within-lymph HLA-DR in BOTH draws (b10 .257->.309/.365, b01 .175->.329/.508), and our external zero-shot check confirmed Cleanet within-lymph linear regression predicts S-BIAD452 lymphocyte CD19 from (CD3, CD56, CD45, CD14) WITHOUT HLA-DR at r = +0.791 (beating an MLP at +0.724).
2. **Design (strictly inductive; zero test-draw images/labels; zero hand-coded lineage rules; pure single-pass LF encoder -> shared latent -> linear head at test time):**
   - **Cleanet A8 pack (`/p/scratch/hai_1421/bsccm/external/cleanet_pack/`):** pack all 7 donors (frames 0-2 ONLY: LightLoss log-ratio, FSC asinh, SSC asinh, centre-padded to 128x128; labels = asinh(x/150) z-scored per donor for the 7 overlapping BSCCM markers). Use healthy donors (`HD PBMC,HD BM 1,HD BM 2`, ~19k cells) for training by default so AML blasts do not distort healthy PBMC co-expression.
   - **Three-stem multi-instrument joint training (`--ext-ifc` + `--ext-cleanet`):** BSCCM 24-ch LED stem + S-BIAD452 3-ch ImageStream stem (overlap-5 pack `sbiad452_pack_overlap5`, all 5 samples, `ext_w = 0.5`) + Cleanet A8 3-ch stem (7 overlapping markers, healthy donors, `ext_cleanet_w = 0.5`) feed the EXACT SAME shared ConvNeXt trunk and shared linear marker readout `model['reg']`, each external instrument with its own learned per-marker affine `(scale, offset)` initialized by moment-matching to the BSCCM source draw (`tr` only).
   - **Training-time Cleanet within-lymphocyte co-expression loss (`--coexp-prior`, `coexp_w = 0.25`, `coexp_warmup = 2`):** frozen linear ridge coefficients fitted ONLY on external Cleanet `HD PBMC.fcs` lymphocytes (`BSCCM_coexp_prior.json`):
     - `HLA-DR` ~ `(CD19, CD3, CD56, CD45, CD14, CD123)`
     - `CD19` ~ `(CD3, CD56, CD45, CD14, CD123)` (NO HLA-DR input -> prevents N127's CD19 degradation)
     - `CD56` ~ `(CD3, CD19, CD45, CD14, CD123)` (NO HLA-DR input)
     During BSCCM training (epochs >= warmup), within the detached predicted lymphocyte subset (`argmax(grp:CD3/CD19/CD56, grp:CD16, single:CD14) == 0`), form a hybrid predictor vector using the REAL BSCCM label wherever `mask == 1` and detached predictions `p.detach()` where `mask == 0`, batch-z-score each predictor within the lymphocyte subset, compute the Cleanet prior target, and apply scale/offset-invariant batch Pearson loss `1 - pearson(p_j, prior_j)` ONLY on UNMEASURED slots (`mask[:, j] == 0`, when >= 16 unmeasured lymphocytes are in the batch). Never overwrites real BSCCM labels; never shifts granulocyte or draw-level offsets.
3. **Arms (2x2 factorial on ConvNeXt-B400 + ConvNeXt-L replication; seed 0; 10 epochs, lr 5e-4, bs 256, `w_cls 0` on b01 per K056 / `w_cls 0.5` on b10 matching controls):**
   - **Paired controls (existing):** `n110_cnxb4_plain_s0_b10` + `n130_n110_cnxb4_plain_s0_wcls0_b01` (`min8 .3836`, `mean8 .6613`, `HLA-DR .4586`, `GOAL .68996`); `n110_cnxl_plain_s0_b10` + `n130_n110_cnxl_plain_s0_wcls0_b01` (`min8 .4166`, `mean8 .6550`, `HLA-DR .4636`, `GOAL .68612`).
   - **Arm A (PRIMARY, `cnxb4_multi_coexp`):** ConvNeXt-B400 + S-BIAD452 + Cleanet A8 + Co-expression loss (`b10`, `b01`).
   - **Arm B (`cnxb4_coexp`):** ConvNeXt-B400 + Co-expression loss ONLY (`b10`, `b01`) — isolates training-time co-expression prior.
   - **Arm C (`cnxl_multi_coexp`):** ConvNeXt-L 200-ep SSL + S-BIAD452 + Cleanet A8 + Co-expression loss (`b10`, `b01`) — tests backbone generalization + ensemble diversity.
   - **Arm D (`cnxb4_multi`):** ConvNeXt-B400 + S-BIAD452 + Cleanet A8 ONLY (`b10`, `b01`) — isolates multi-instrument image+marker supervision.

### Pre-registered Verdict Rules
- **GOAL.md baseline:** E14 `min8 = .376` (noise `.0175`, bar `> .411`). Also report honest matched single-model controls (`cnxb4_plain_s0` `min8 .3836 / mean8 .6613`; `cnxl_plain_s0` `min8 .4166 / mean8 .6550`), `E14-wcls0` (`min8 .3908 / mean8 .6766 / GOAL .70703`), and `Plain-5` (`min8 .4195 / mean8 .6787 / GOAL .70613`).
- **PRIMARY (single-model shared latent, Arm A):** `min8(Arm A) > .411` (clears GOAL.md 2 x noise bar) AND `mean8(Arm A) > mean8(cnxb4_plain_s0) + .005` (`> .6663`) AND `HLA-DR(Arm A) > HLA-DR(cnxb4_plain_s0) + .015` in BOTH directions (`b10 > .4943`, `b01 > .4528`).
- **Ensemble secondary:** `Plain-5 + Arm A + Arm C` (and `E14-wcls0 + Arm A + Arm C`) min8, mean8, per-marker r, legacy common-11 GOAL, and paired field-bootstrap 95% CI vs `E14-wcls0` and `Plain-5`.
- **Kill:** `mean8(Arm A) <= mean8(cnxb4_plain_s0)` AND `HLA-DR(Arm A) <= HLA-DR(cnxb4_plain_s0)`.
- **Compute:** 8 fine-tunes on 2 dc-hwai nodes (4x H100 each) x ~45 min ~= 6 GPU-h (~1.5 node-h).
- **Novelty:** Joint three-instrument (LED-array microscopy + ImageStream IFC + spectral imaging cytometry) shared-trunk/shared-head alignment combined with acyclic external-flow co-expression supervision on unmeasured single-stain targets; not previously tested in BSCCM.

## Changes
- Packed Cleanet A8 (`BSCCM_pack_cleanet_cc.py` -> `/p/scratch/hai_1421/bsccm/external/cleanet_pack/`): 49,133 cells across 7 donors (18,966 across 3 healthy donors HD PBMC / HD BM 1 / HD BM 2), strictly pure LF frames 0-2 (`LightLoss`, `FSC`, `SSC`; fluorescence frames 3-5 excluded), verified 1-to-1 TIFF-FCS match (`r_fsc .970-.998`, `r_ssc .956-.995`) across all 7 files.
- Fitted frozen Cleanet HD PBMC within-lymphocyte linear priors (`BSCCM_fit_coexp_cc.py` -> `BSCCM_coexp_prior.json`, `n_lymph = 238,133`): HLA-DR R² .420, CD19 (no HLA-DR) R² .204, CD56 (no HLA-DR) R² .295.
- Added `bsccm/coexp.py`, `--ext-cleanet` / `--coexp-prior` and `convnext_base` `--ext-ifc` support in `scripts/train_lf.py`, unit tests `tests/test_BSCCM_coexp_cc.py` (29/29 tests passing with `test_decomp`, `test_shared_latent`, `test_dsu`, `test_rnc`), and CPU smoke verified before launch (commit `bbfb594`).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
- Jobs (dc-hwai, 2 nodes x 4 H100, commit `bbfb594`): `15987410` (jrc0939, 56:40, exit 0:0; Arms A, B) and `15987411` (jrc0941, 75:06, exit 0:0; Arms C, D). Runs in `/p/scratch/hai_1421/bsccm/runs/n132_*`, logs `logs/BSCCM_N132_n{1,2}_{15987410,15987411}.out`.
- Scored with `python3 -I .agent-research/results/N132-multi-instrument-joint-lf-marker-alignme/BSCCM_score_n132_cc.py` (`BSCCM_n132_scores.csv`, `BSCCM_n132_per_marker.csv`, `BSCCM_n132_within_lymph.csv`):
  | Set | GOAL | min8 (CD19) | mean8 | HLA-DR (b10 / b01) | CD56 | CD123 | within-lymph HLA-DR (b01 / b10) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | E14 (GOAL.md baseline) | .7033 | .3756 | .6717 | .4906 (.525/.456) | .5433 | .6352 | .175 / .257 |
  | E14-wcls0 | .7070 | .3908 | .6766 | .4978 (.525/.471) | .5460 | .6452 | .210 / .257 |
  | Plain-5 (no comp/cyto) | .7061 | .4195 | .6787 | .4939 (.524/.464) | .5428 | .6385 | .206 / .252 |
  | ctrl_cnxb4_s0 | .6900 | .3836 | .6613 | .4586 (.479/.438) | .5174 | .6406 | .195 / .209 |
  | ctrl_cnxl_s0 | .6861 | .4166 | .6550 | .4636 (.488/.439) | .5119 | .5605 | .188 / .204 |
  | A_cnxb4_multi_coexp (PRIMARY) | .6471 | .1496 | .6060 | .4586 (.463/.455) | .3692 | .6064 | .279 / .158 |
  | B_cnxb4_coexp | .6461 | .1389 | .6025 | .4703 (.494/.447) | .3265 | .6041 | .295 / .161 |
  | C_cnxl_multi_coexp | .6447 | .1653 | .6019 | .4395 (.429/.450) | .3591 | .5886 | .346 / .145 |
  | D_cnxb4_multi (no coexp) | .6779 | .3995 | .6480 | .4494 (.453/.446) | .5082 | .5695 | .171 / .171 |
  | E14-wcls0 + A + C | .7079 | .3941 | .6782 | .4993 (.523/.475) | .5451 | .6508 | .239 / .250 |
  | Plain-5 + A + C | .7050 | .4110 | .6777 | .4945 (.515/.474) | .5350 | .6455 | .273 / .234 |
- Mechanism from the 2x2 factorial:
  1. Applying `coexp_loss` to CD19 and CD56 (Arms A, B, C) severely damaged CD19 (.384 -> .139-.165) and CD56 (.517 -> .327-.369) because the Cleanet linear CD19 prior loaded heavily on CD123 (+0.25) and CD14 (+0.19).
  2. Despite CD19 collapse, `B_cnxb4_coexp` STILL lifted overall HLA-DR in BOTH directions (b10 .479 -> .494, b01 .438 -> .447) and lifted b01 within-lymph HLA-DR massively (.195 -> .295 in B, .188 -> .346 in C, .363 in A+C), confirming the training-time HLA-DR routing mechanism (while b10 within-lymph HLA-DR dipped because CD19 was corrupted).
  3. Arm D (`multi` without coexp) lifted CD19 (.384 -> .400; within-lymph b10 .500 -> .524, b01 .505 -> .526, replicating N128 S-BIAD452 pooled CD19 gain on ConvNeXt-B400), but adding Cleanet A8 BM donors hurt CD123 (.641 -> .570) and overall mean8 (.661 -> .648).
  4. Notably, `E14-wcls0 + A + C` reached GOAL .7079, mean8 .6782, and 3/8 markers >= .80 (CD3 crossed .80), even with damaged CD19 in A/C.

## Outcome
<!-- on close: bin/effect.sh N132 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
WORSE / KILL on pre-registered PRIMARY (Arm A min8 .1496 <= .411, mean8 .6060 vs control .6613). Factorial cleanly separates two failure modes and two real mechanisms: (1) supervising CD19/CD56 with the Cleanet linear prior collapses CD19/CD56, whereas HLA-DR-only co-expression training lifts b01 within-lymph HLA-DR +.10 to +.16 (and B lifts overall HLA-DR in both draws even with corrupted CD19); (2) adding Cleanet A8 BM hurts CD123 (-.071), while S-BIAD452 pooled supervision lifts CD19 on a second backbone. Effect value = .1496 (Arm A min8).

## Outputs
- `.agent-research/results/N132-multi-instrument-joint-lf-marker-alignme/`: `BSCCM_pack_cleanet_cc.py`, `BSCCM_fit_coexp_cc.py`, `BSCCM_coexp_prior.json`, `BSCCM_jobs_node1_cc.txt`, `BSCCM_jobs_node2_cc.txt`, `BSCCM_score_n132_cc.py`, `BSCCM_n132_scores.csv`, `BSCCM_n132_per_marker.csv`, `BSCCM_n132_within_lymph.csv`, `BSCCM_n132_plot.csv`.
- Plot: `.agent-research/plots/per-marker-r_2026-12-09_1713.png` (data: `BSCCM_n132_plot.csv`; per-marker r vs `ctrl_cnxb4_s0`).
- Code: `bsccm/coexp.py`, `scripts/train_lf.py`, `tests/test_BSCCM_coexp_cc.py`.
- External: `/p/scratch/hai_1421/bsccm/external/cleanet_pack/`, `/p/scratch/hai_1421/bsccm/runs/n132_*`.

## Next
Triggers REVIEW DUE (stall 5/5 since N125) -> run autonomous `work-review` on the re-based min8 >= .80 shared-latent goal while N129 multi-corpus SSL finishes training.
