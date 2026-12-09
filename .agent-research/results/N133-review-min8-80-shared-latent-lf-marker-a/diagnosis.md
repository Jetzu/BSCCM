# N133 Diagnosis: Where the Gap to min8 >= 0.80 Lives (2026-12-09)

## 1. Current State vs. Ceilings (Verified on Disk)
From `N130` (`n130_per_marker.csv`), `N126` (`BSCCM_per_marker_ceiling_cc.csv`), and our `N132` diagnostic decompositions:

| Marker | E14-wcls0 | Plain-5 (no comp/cyto) | Within-FOV r (E14-wcls0, b10/b01) | Null-label ceiling r_max (primary / cons.) | Primary Bottleneck |
| --- | --- | --- | --- | --- | --- |
| CD19 | .391 | **.420** (Strong-plain .426; N128 L+IFC .436) | .576 / .572 | .749 / .42 | **BOTH**: FOV-bg label noise (`fovVarShare y=.61/.47`) + weak within-lymph B-vs-T signal (`r=.48-.53`) + legacy `tpfov`/`cytoland` drag (-0.03) |
| HLA-DR | .498 | .494 | .517 / .513 | **.962 / .90** | **100% MODEL/ALIGNMENT**: within-lymph B-vs-T routing missing (`r=.21/.26` vs N127 Cleanet prior `.365/.508` and N132 b01 `.346`) + Gran vs Lymph draw-shift offset |
| CD56 | .546 | .543 | .590 / .682 | .763 / .13-.24 | **BOTH**: FOV-bg label noise (`fovVarShare y=.42/.36`) + within-lymph NK separation (`r=.52-.61`) |
| CD123 | .645 | .639 (B400 plain .642) | .664 / .688 | **.980 / .96** | **100% MODEL/DATA**: ultra-rare positives (~1-2% pDC/baso, <0.3 pos/batch in `bs=256`); longer SSL jumped B200->B400 `+.047` (`.595->.642`) |
| CD45 | .785 | .785 | .720 / .836 | .999 | Close to .80; within-lymph r only `.34/.42` |
| CD3 | .798 | .799 (E14+N132 .800+) | .844 / .781 | .984 | At .80 threshold; within-lymph T vs B/NK `.63/.54` |
| CD14 | .845 | .843 | .854 / .884 | .966 | Already >= .80 |
| CD16 | .905 | .907 | .920 / .901 | 1.000 | Already >= .80 |

## 2. Three Distinct Bottlenecks (Not One)
1. **Sparse 1-of-8 training supervision + short plain fine-tuning (`bs=256`, 10 ep, only ±4 px shift aug):**
   - Every BSCCM single-antibody cell supervises ONLY 1 of 8 markers. On a CD19 slide, HLA-DR/CD3/CD56 get zero gradient; on a CD3 slide, CD19/HLA-DR get zero gradient; on a random batch of 256 in b10, CD19 has ~8 labelled cells (<1 B cell/batch) and CD123 has <0.3 positive cells/batch!
   - Prior noisy-student distillation (`N040/N099/N108`) gave the largest single-model jump (`+.0103`, 19/22 targets) by providing dense 11-target supervision on all 120k–228k source cells, yet was NEVER applied to ConvNeXt-B400 / ConvNeXt-L, NEVER combined with `--w-cls 0`, and NEVER combined with **Cleanet HLA-DR-only external refinement** on source-draw lymphocytes!
2. **Asymmetric transfer of external co-expression (proven by N127 + N132):**
   - **HLA-DR** benefits hugely from Cleanet PBMC co-expression routing (`+0.10` to `+0.33` within lymph!) because CD19/CD3/CD56 carry strong B-vs-T signal (`R² = .42`), whereas **CD19 and CD56** are HURT when forced toward linear external priors (`N127`, `N132`). The fix is **asymmetric / target-selective external co-expression supervision**: supervise ONLY `HLA-DR` (not CD19/CD56!) from Cleanet, keeping CD19/CD56 purely grounded in real BSCCM (+ whole-blood S-BIAD452) supervision!
3. **Encoder representation & cross-instrument diversity (N110, N128, N129):**
   - Longer in-domain SSL (`B200 -> B400`) lifted CD123 `+.047` and CD19 `+.038`, while `S-BIAD452` whole-blood pooled two-stem lifted CD19 on BOTH ConvNeXt-L (`+.019`, `.417->.436`) and ConvNeXt-B400 (`+.016`, `.384->.400`, within-lymph up in both draws!).
   - `N129` (currently running on `jrc0929`) directly tests multi-corpus SSL (`BSCCM + 336k external LF WBCs`) and `ConvNeXt-L` continuation (`L200 -> L350`).
   - Meanwhile, the legacy `E14` composition includes `tpfov` and `cytoland` members that depress CD19 by `-0.03` vs `Plain-5` (`.420` vs `.391`).
4. **Hard measurement limit on v10 labels (K054, N126):**
   - Even an infinite-capacity model cannot reach `r = .80` on v10 CD19 (`r_max <= .749`) or CD56 (`r_max <= .763`) due to FOV-level background noise (`fovVarShare y = .61/.47`). We must report BOTH v10 `min8` AND within-FOV `min8` / `mean8` / model-limited targets (`HLA-DR`, `CD123`, `CD45`, `CD3`), and only change v10 labels if explicitly approved by the user.

## 3. Falsifiers
- **F1 (HLA-DR-only coexp + S-BIAD452 whole-blood two-stem):** If restricting `--coexp-prior` to `HLA-DR` ONLY (removing CD19/CD56 targets and removing Cleanet BM images) fails to lift `HLA-DR` by `> +0.02` while preserving `CD19 >= control`, then training-time Pearson co-expression loss is insufficient and dense teacher distillation is needed.
- **F2 (Cleanet-refined dense Noisy Student on ConvNeXt-B400/L):** If distilling a multi-architecture source-draw plain teacher ensemble (with HLA-DR refined on source-draw lymphocytes via Cleanet + real source labels!) into a single ConvNeXt-B400 / ConvNeXt-L student fails to beat both `ctrl_cnxb4_s0` (`min8 .384 / mean8 .661`) and `E14` (`min8 .376`, bar `.411`), then single-model shared-latent capacity/supervision density is not the bottleneck.
- **F3 (Rare-positive / target-balanced sampling + stronger fine-tune aug + EMA):** If balanced sampling of single-marker slides + stronger LED/scale/Mixup augmentation + EMA on `ConvNeXt-B400` fails to lift `CD123` (`> .66`) and `CD19` (`> .43`), then fine-tuning optimization is already saturated and only SSL/external data can move it.
