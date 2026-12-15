# N158 Diagnosis Red-Team Report

**Verdict: CHALLENGED (not "NOTHING BREAKS").** `diagnosis.md` identifies real `CD19` `ONLY_GLOB` contamination and uncalibrated margins, but misquotes evidence tables, misattributes `B -> Neutro` to logit-scale collapse, proposes two harmful interventions (`consensus FOV-gate masking`, `negative-cell autofl decorrelation`), and relies on `n=10` `b01` `split-2` B cells (`10 pp/cell` noise).

## 1. Factual & Code Discrepancies
- **Gate audit (`BSCCM_n158_gate_audit.csv`):** Draw 0 `CD19` `ONLY_GLOB` is **`28.13%` (`128/455` in `46/2,859` FOVs)**, not `31.6%` (`144/455`, `62/2,859`); Draw 1 is **`14.53%` (`17/117` in `8/863` FOVs)**, not `16.2%` (`19/117`, `10/863`).
- **Mixed models:** `diagnosis.md` mixes `N157` standalone AUROCs (`T vs B 0.9744 b10 / 0.8700 b01`, `B vs NK 0.8929 b01`) with `L_mix` (`0.25*N157 + 0.25*N148 + 0.50*N151`, `BSCCM_n158_lymph_errors.csv`: `T vs B 0.9669 / 0.8754`, `B vs NK 0.8795 b01`, `T vs NK 0.8909 / 0.8697`, `B->Neut 17.9–20.0%`).
- **Cleanet & `dual_zoom`:** `cleanet_pack` (`bsccm/coexp.py`) has **7** markers (`CD45, CD123, CD19, CD56, CD14, HLA-DR, CD3`), not `26`-marker labels, and `N156` trained on `HD PBMC, HD BM 1, AML BM 1..4` (**4/6 donors are AML bone marrow**). In `scripts/train_lf.py`, `dual_zoom > 1` is blocked by `EXT_CL` (L157) and `EXT_LP` (L217), **not** `EXT` (`--ext-ifc`, L144).

## 2. Simpler Explanation & Core Challenges
1. **Simpler explanation — uncalibrated binary logits (`lin_pos_w_cap=6.0`, `lin_la_tau=0.5`, shift-invariant AUROC):**
   All of `N148/N151/N157` used `lineage_w=0.5`, `lineage_auc_w=0.25`, `lin_la_tau=0.5`, `lin_pos_w_cap=6.0` (with `ext_lin_w=0` on `75%` of `L_mix`). Subtracting half the prior log-odds (`tau_la=0.5`) and capping `pos_w` at `6.0` (vs true `n_neg/n_pos = 27–65` for `B`, `21–46` for `NK`) leaves `L_mix[NK]` mean at **`-3.498` (`b10`) / `-3.332` (`b01`)** vs `T` **`-1.570 / -1.376`** and `Neutro` **`+2.747 / +2.921`**. Column z-scoring `L_mix` (`0` GPU-h) immediately lifts `b10` `NK` recall **`50.0% -> 70.6%`** (`NK->T`: `41.2% -> 14.7%`; `bal3`: `0.679 -> 0.708`) and `b01` `NK` **`73.2% -> 83.9%`** without changing features.
2. **Claim 2 (`std(L_B)` collapse) does NOT cause `B -> Neutro`:**
   Under column z-scoring (`mean=0, std=1` for all 6 classes), **`B -> Neutro` stays identically `17.9%` (`7/39`, `b10`) and `20.0%` (`2/10`, `b01`)**. Breakdown on `L_mix` proves why: `6/7` (`b10`) and `2/2` (`b01`) `B -> Neutro` errors are `ONLY_GLOB` labels (`6/9` and `2/4` predicted Neutro), whereas clean `BOTH(g&w)` B cells have **`1/30 (3.3%)`** (`b10`) and **`0/6 (0.0%)`** (`b01`) `B -> Neutro`. Lower `std(L_B)` (`0.935 / 1.370`) reflects `1.5–3.6%` prevalence vs `~50%` bimodal `Neutro` (`4.35`), not logit collapse causing Neutro ties.
3. **Consensus FOV-gate masking (`ONLY_GLOB` + `ONLY_WF`) breaks `CD16` and drops dim `NK`:**
   - On `CD16` (`Neutro`), **`75.4%` (`3,466/4,594` Draw 0) and `68.6%` (`11,262/16,411` Draw 1)** are `ONLY_GLOB` (`77.0%` of `b10` `split-2` `ONLY_GLOB`, `n=370`, are morphological neutrophils) because high-neutrophil FOV medians exceed `thr_wf`. Consensus masking destroys ~70% of Neutro positives.
   - On `CD56` (`NK`), `ONLY_WF` holds `265` (Draw 0) and `848` (Draw 1) cells that are **`82.1%` (`b10`, `n=39`) / `73.1%` (`b01`, `n=67`) morphological lymphocytes**; masking `ONLY_WF` discards ~45–47% of true dim NK cells. On `CD19`, `thr_wf` drops to `0.273 / 0.246`, making `ONLY_WF` (`489 / 136`) larger than `BOTH` (`327 / 100`) at only `50.0%` lymphocyte morphology (`split-2` `n=18 / 6`).
4. **Negative-cell `autofl` decorrelation suppresses genuine NK LGL biology:**
   On `BOTH(g&w)` lymphocytes, **`P[autofl]` is `+0.60` to `+0.85` SD higher in `NK` than `T` on both draws** (`b10`: `-0.083` vs `+0.765`; `b01`: `+0.051` vs `+0.653`), and **`P[autofl]` alone gives `T vs NK` AUROC = `0.6971` (`b10`) / `0.8229` (`b01`)**. `corr(L_NK, P[autofl])` is stronger inside true `NK` (`0.460 / 0.712`) than true `T` (`0.405 / 0.637`). Linearly residualizing `L_mix[:, NK]` on `P[autofl]` using the `true T` slope (`1.098` `b10`, `1.363` `b01`) **crashes `T vs NK` AUROC `0.8945 -> 0.8537` (`b10`) and `0.8735 -> 0.8168` (`b01`)** (`L_NK` alone: `0.9002 -> 0.8224`, `0.8319 -> 0.7645`).
5. **`b01` `split-2` B recall (`n=10`) is noise-dominated:**
   `b01` `split-2` has only **`n=10` `CD19+`** cells (`6` `BOTH`, `4` `ONLY_GLOB`; `1` cell = `10.0 pp`, 95% Wilson CI `[10.8%, 60.3%]` at `3/10`), whereas full `Batch 1` (`split 0+1+2`, all unseen in `b0to1`) has **`117` `CD19+`** cells.

## 3. Concrete Falsifiers & Fixes

1. **Marker-selective FOV gating (`CD19/CD3/CD56/CD123` `ONLY_GLOB` mask; keep `CD16/CD14` global; reclaim `CD56` `ONLY_WF`)**
   - *Tests/moves:* Eliminates `CD19` neutrophil fakes without wiping out `75%` of `Neutro` or `45%` of dim `NK`. *Expected:* `B_both` purity `+28%`, `NK` recall `+5–10 pp`. *Falsifier/cost:* **0 GPU-h** `BOTH(g&w)` vs `glob` eval + **~0.5 GPU-h** 1-seed 5-ep Stage-2 (~15 LOC in `bsccm/lineage.py`).
2. **Source-draw OOF 6-way bias/temp calibration + `lin_pos_w_cap=30, tau_la=1.0` + lymph-only `within_slide_auc`**
   - *Tests/moves:* Separates head calibration/ranking-pair dilution from feature ceiling. *Expected:* `b10 NK` `+15–20 pp`, `bal3` `+3–6 pp`. *Falsifier/cost:* **0 GPU-h** source-OOF calibration on `N157` ckpts + **~0.5 GPU-h** 1-seed Stage-2 (~30 LOC in `bsccm/lineage.py`).
3. **FOV-mean `P[autofl]` residualization (keep within-FOV `P[af]` LGL signal)** vs negative-cell decorrelation
   - *Tests/moves:* Removes slide/illumination shift without erasing per-cell NK LGL contrast (`0.70–0.82` AUROC). *Expected:* Holds `T vs NK >=0.87/0.89` while cutting `b01 T->NK`. *Falsifier/cost:* **0 GPU-h** post-hoc `FOV_mean(P[af])` subtraction on `L_mix` + **~0.5 GPU-h** ablation (~20 LOC).
4. **Full held-out-draw `B` reporting (`Batch 1 n=117` alongside `split-2`) + Healthy-only Cleanet (`HD PBMC/BM`, drop `AML BM 1..4`)**
   - *Tests/moves:* Cuts `b01 B` binomial SE `~3.4x` and removes AML blast confounding while adding Cleanet's 5 healthy lineage markers (`CD3/19/56/14/123`). *Expected:* Stable `b01 B` eval + cleaner `T/B/NK` alignment. *Falsifier/cost:* **0 GPU-h** read-only `Batch 1` audit on `N157` + **~1.0 GPU-h** 1-seed `N156` run (~25 LOC).
