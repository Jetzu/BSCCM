# N158 Quantitative Bottleneck Diagnosis (Corrected after Red-Team & Assumption-Breaker Audits)

Evidence files: `.agent-research/results/N158-review-lymphocyte-t-b-nk-classification/BSCCM_n158_gate_audit.csv`, `BSCCM_n158_lymph_errors.csv`, and `agents/{redteam,assumption_breaker,outsider,lit_lymphocytes}.md`.

## 1. Where the gap lives: noisy global B/NK gates, capped multi-label calibration, cross-cohort NK contradictions, and FOV autofluorescence drift
On held-out `split-2`, our cross-family ensemble (`0.25*N157 + 0.25*N148 + 0.50*N151`, `BSCCM_n158_lymph_errors.csv`) separates lymphocyte subtypes strongly by pairwise ranking:
- `T vs B` AUROC: `0.9669` (`b10`) / `0.8754` (`b01`)
- `T vs NK` AUROC: `0.8909` (`b10`) / `0.8697` (`b01`)
- `B vs NK` AUROC: `0.9781` (`b10`) / `0.8795` (`b01`)
Yet 6-way raw argmax recall remains severely suboptimal on lymphocytes (`B = 40.8–44.5%`, `NK = 50.0–73.2%`, `b01 T = 66.0%`), with `17.9%` (`b10`) / `20.0%` (`b01`) `B -> Neutro`, `21.5%` `b01 T -> NK`, and `41.2%` `b10 NK -> T`. Audited mechanisms:

1. **Marker-specific global FOV-offset contamination in training & eval gates (NOT uniform across markers):**
   - `BSCCM_n158_gate_audit.csv` (`cnt >= 3` FOV median check): on `CD19` (`B`), **`28.13%` (`128 / 455` across `46 / 2,859` FOVs) in Draw 0** and **`14.53%` (`17 / 117` across `8 / 863` FOVs) in Draw 1** fail the within-FOV median gate (`ONLY_GLOB`). Red-Team verified that `6/7` (`b10`) and `2/2` (`b01`) `B -> Neutro` errors sit inside `ONLY_GLOB`, whereas clean `BOTH(g&w)` `B` cells have only `1/30 (3.3%)` (`b10`) and `0/6 (0.0%)` (`b01`) `B -> Neutro`!
   - By contrast, on `CD16` (`Neutro`), `75.45%` (Draw 0) / `68.62%` (Draw 1) fail within-FOV median gating simply because dense neutrophil FOVs raise the FOV median above `thr_wf` -> **never apply `ONLY_GLOB` masking to `CD16` (`Neutro`) or `CD14` (`Mono`)!**
   - Meanwhile on `CD56` (`NK`), **`265` Draw-0** and **`848` Draw-1** within-FOV positives (`ONLY_WF`) are **`73.1–82.1%` morphological lymphocytes** currently labeled `y_NK = 0` by the global gate (`64.1%` already predicted NK on `b10`). Masking `CD56` `ONLY_WF` (or reclaiming `pw` as NK positives) prevents false negative supervision on dim NK cells.

2. **Severely suppressed NK/B logit calibration from `lin_pos_w_cap=6.0`, `lin_la_tau=0.5`, shift-invariant ranking, and `LymphoMNIST` `(0,1)` drift:**
   - Red-Team showed that `L_mix[NK]` mean sits at **`-3.498` (`b10`) / `-3.332` (`b01`)** vs `T` `-1.570 / -1.376` because `pos_w_cap=6.0` (vs inverse prevalence `27–65x`) + `tau_la=0.5` + shift-invariant `within_slide_pairwise_auc_loss` under-calibrate rare NK/B thresholds. Simply column z-scoring lifts `b10 NK` `50.0% -> 70.6%` (`NK->T`: `41.2% -> 14.7%`) and `b01 NK` `73.2% -> 83.9%`.
   - Further, Assumption Breaker showed `masked_ext_lineage_ce` on `LymphoMNIST` (`active_cols=(0,1)`) gives **zero gradient** against `L_NK`/`L_Neut`, while `S-BIAD452` (`NK = CD56+ & ~CD3`) conflicts with BSCCM (`CD56+` includes `CD3+CD56+` NKT), and unweighted `within_slide_pairwise_auc_loss` spends ~80% of its gradient on trivial myeloid negatives.

3. **Slide/FOV-level `autofl` drift vs genuine per-cell NK LGL `autofl` signal:**
   - Within true `T` cells, `corr(L_NK, predicted_autofl) = 0.637` (`b01`) and `0.405` (`b10`). However, Red-Team proved `P[autofl]` is **genuinely `+0.60–0.85` SD higher in clean `BOTH` NK vs T** (`AUROC = 0.697 b10 / 0.823 b01` from `P[af]` alone), so per-cell residualization destroys NK accuracy (`0.895 -> 0.854`, `0.874 -> 0.817`). Removing **FOV-mean** `autofl` drift (`af_fov`) instead of per-cell `autofl` breaks FOV-level illumination shortcuts while preserving 100% of intracellular LGL granularity.

4. **Unused Healthy Cleanet A8 5-lineage labels + small-field `128px` lymphocyte detail:**
   - `cleanet_pack` has **7 markers** (`CD45, CD123, CD19, CD56, CD14, HLA-DR, CD3`), yet `N156` used only regression (`0` lineage CE) and mixed `4/6` AML bone marrow donors (`AML BM 1..4`) with healthy PBMC/BM. Using **healthy-only Cleanet** (`HD PBMC, HD BM 1, HD BM 2`) + its `5`-lineage labels (`T, B, NK, Mono, Baso/pDC`) aligns `T/B/NK/Baso` without AML blast confounding.
   - `b01` `split-2` has only `n=10` `CD19+` (`6` `BOTH`) cells -> full unseen `Batch 1` (`n=117` `CD19+`) must also be reported to suppress `10 pp/cell` binomial noise.

## 2. Explicit Falsifiers
- **F1 (Calibration + Marker-Selective Gate + Hard-Neg Ranking, `N159`):** Replacing `global` gates on `(T, B, NK, Baso)` with marker-selective FOV cleaning (`CD19/CD3/CD123` `ONLY_GLOB` masked, `CD56` `ONLY_WF` reclaimed or masked), `pos_w_cap=35.0`, `tau_la=1.0`, Cosine-weight `lin` head (unnormalized `reg` `h`), `hard_neg_tau=0.5`, and `af_fov` negative decorrelation + Healthy Cleanet 5-lineage CE must lift both `global_v10` & `BOTH(g&w)` `bal_raw`, `T/B/NK` `bal3`, `macro_prauc`, and `b10 NK` recall without hurting `CD123`.
- **F2 (Dual-Zoom + Hierarchical Coarse-to-Fine Lymphocyte Head, `N160`):** Isolating `LymphoMNIST` `(T,B)` strictly inside `P(T,B,NK | Lymph)` (`HierLymphHead`) while zooming (`dual_zoom=2`, `64x64` center = 4x pixel area) tests whether within-lymphocyte `T/B/NK` separation beats `N159` and avoids `LymphoMNIST` `(0,1)` `L_NK` drift.
- **F3 (Multi-Corpus `SuperBloom-L` with `N159` Upgrades + Cleanet 5-Lin, `N161`):** Tests whether scaling these exact lymphocyte upgrades onto the 304M hematology ViT-Large beats both `N151/N153` ViT-L and cross-family ensembles on `bal_raw`, `macro_prauc`, `mean8`, and `min8`.
