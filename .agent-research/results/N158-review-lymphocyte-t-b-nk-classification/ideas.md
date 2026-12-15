# N158 Synthesis & Portfolio Ideas (`P(success) x gain / cost` ranked)

All ideas from `agents/{redteam,assumption_breaker,outsider,lit_lymphocytes}.md` were deduplicated, screened against `declined.md`, and ranked below.

## Chosen Portfolio (`N159`–`N161`: 2 `paradigm`, 1 `module`, 0 `knob`)

1. **`N159` (`paradigm`) — Marker-Selective FOV Gate Cleaning + Healthy Cleanet 5-Lineage Supervision + Calibrated Cosine-Weight Lineage Head + Hard-Negative Ranking + FOV-Mean Autofluorescence Decorrelation (`ConvNeXt-B`, Stage-1 -> Stage-2)**
   - *P(success) x gain / cost:* Highest (`~0.80` probability of major `+6–15 pp` lymphocyte jump, ~`6 GPU-h` total).
   - *Mechanism:*
     - **Marker-selective FOV cleaning (`CD19/CD3/CD123`):** Mask `ONLY_GLOB` + `ONLY_WF` gray-zone cells (`m_bin=False` where `pg != pw`), removing `28.1%` Draw-0 / `14.5%` Draw-1 `CD19` neutrophil spikes (`6/7` `b10` & `2/2` `b01` `B -> Neutro` errors) without touching `CD16`/`CD14` (`75%` Neutro in neutrophil-dense FOVs). On `CD56` (`NK`), reclaim/keep `ONLY_WF` (`pw` or mask gray-zone — `N159` tests gray-zone mask + `N160` tests `CD56` `ONLY_WF` reclaim!) so dim NK cells (`265` Draw-0 + `848` Draw-1) stop receiving `y_NK = 0`.
     - **Uncapped prior calibration (`lin_pos_w_cap=35.0`, `lin_la_tau=1.0`):** Fixes `L_NK` `-3.50` / `-3.33` log-odds bias proven by Red-Team (`0` GPU-h col-z jumped `b10 NK` `50% -> 71%`).
     - **Weight-normalized Cosine-ResMLP `lin` head (`scale=12.0` inside `model['lin']` ONLY):** Fixes minority `B` weight-norm shrinkage without normalizing shared trunk `h` for `reg` (`CD123`/`HLA-DR`/`CD14`/`CD16` norms stay intact).
     - **Hard-negative weighted within-slide pairwise AUROC (`hard_neg_tau=0.5`) + FOV-mean autofl decorrelation (`lin_af_decorr=0.1` on `af_fov`):** Focuses lymphocyte margins on `T/B/NK` lookalikes rather than ~80% myeloid negatives, and breaks slide/FOV autofl drift without suppressing genuine per-cell NK LGL granularity (`0.70–0.82` AUROC).
     - **Healthy Cleanet A8 5-lineage CE (`HD PBMC, HD BM 1, HD BM 2`):** Drops AML blasts (`AML BM 1..4`) per Red-Team and supervises `T/B/NK/Mono/Baso` directly.
   - *Falsifier:* Must beat `N157` (`bal_raw 0.6624`, `macro_prauc 0.6912`, `T/B/NK` `bal3`, `b10 NK`) on both `global_v10` and `BOTH(g&w)` without collapsing `CD123`.

2. **`N160` (`paradigm`) — Dual-Zoom (`64x64` Center + `128px` Full) + Hierarchical Coarse-to-Fine Lymphocyte Head (`P(Lymph) * P(T,B,NK | Lymph)`) + `CD56` Dim-NK Reclaim (`ConvNeXt-B`, Stage-1 -> Stage-2)**
   - *P(success) x gain / cost:* High (`~0.60`, high structural upside for `T vs B vs NK`, ~`8 GPU-h` total).
   - *Mechanism:* Enables `--dual-zoom 2` across BSCCM + `S-BIAD452` + `Cleanet` + `LymphoMNIST` (`4x` pixel area on central lymphocyte chromatin/granules) paired with `HierLymphHead`: 4-way coarse `[Lymph, Mono, Neutro, Baso/pDC]` + conditional 3-way fine `[T, B, NK]`. Crucially, `LymphoMNIST` (`T, B` only) supervises **only** `fine_3[:, :2]` (`P(T, B | Lymph)`), eliminating `L_T`/`L_B` drift relative to `L_NK`/`L_Neut` diagnosed by Assumption Breaker! Also reclaims `CD56` `ONLY_WF` (`pw` positive gate) and uses source-draw OOF calibration check.
   - *Falsifier:* Must improve within-lymphocyte `3-way bal3` and `T_vs_B`/`T_vs_NK`/`B_vs_NK` AUROC over `N159` & `N157`, while holding `CD123 >= 0.56`.

3. **`N161` (`module`) — Multi-Corpus Lymphocyte-Focused `SuperBloom-L` (304M Hematology ViT-Large) with `N159` Cosine-Hard-Neg Upgrades & Healthy Cleanet 5-Lineage CE (Stage-1 -> Stage-2)**
   - *P(success) x gain / cost:* High (`~0.70`, essential cross-family diversity for `CrossFam` Super-Ensemble, ~`12 GPU-h` total; total portfolio `~26 GPU-h` across 3 families — wait check total GPU-h cleanly under JURECA allocation).
   - *Mechanism:* Integrates the exact `N159` lymphocyte upgrades (marker-selective consensus gates, cosine `lin` head, `pos_w_cap=35`, `tau_la=1.0`, `hard_neg_tau=0.5`, Healthy Cleanet 5-lineage CE + `S-BIAD452` + `LymphoMNIST`) onto `SuperBloom-L` (`224px`, ViT-safe `--led-drop 0.0`, `--grad-ckpt 1`), followed by 5-ep Stage-2 BSCCM equivariant polish.
   - *Falsifier:* Must beat `N151/N153` `SuperBloom-L` (`bal_raw 0.6377/0.6482`, `macro_prauc 0.6595`) and lift `CrossFam` (`min8`, `mean8`, `bal_raw`, `macro_prauc`, `T/B/NK`).

## Parked for Future Cycles (`notebook/TODO.md`)
- **Inductive per-image outer-ring (`r > R_cell`) optical stem + background pedestal subtraction** (`outsider #1` / `assumption_breaker #3`): zero-leakage physical FOV-pedestal removal preserving intracellular LGL cues; requires new multi-epoch SSL pretraining on altered 24-ch inputs.
- **Joint-cohort external `K~20` GMM prior + Empirical Bayes training-FOV random effects on continuous regression** (`outsider #3` / `assumption_breaker #1`): removes `~97%` negative FOV pedestal from continuous `CD19`/`CD56` regression (`CD19`/`CD56` `r` ceiling lever).
- **Cross-angle Phase (`BF+DPC`) <-> High-NA Darkfield I-JEPA SSL** (`outsider #4`): multi-angle physical SSL without pixel-MAE.
- **S-BIAD452 NKT (`CD3+CD56+`) separation / BF asymmetric teacher** (`assumption_breaker #2` / `outsider #5`).
- **Source-draw OOF 6-way logit bias/temperature calibration** (will be tested at `0` GPU-h inside `N159`–`N161` scoring!).

## Open Dataset Audit Conclusion
- `idr0120` (`33,390` adherent T/NK immunological synapse images, CC BY 4.0) and `Chiu 2026` SRS (`3.61 GB` T/B, CC BY 4.0): lack resting whole-blood/PBMC compatibility or lack B / NK cells respectively.
- `Zenodo 4738936`: Mouse retina/photoreceptor soRT-FDC (not WBCs; rejected).
- `Aharoni 2025` (`10.1117/1.JBO.30.1.016007`): Request-walled (flag to user).
