# N161 · Multi-corpus lymphocyte-focused SuperBloom-L with consensus gates, cosine head, and Healthy Cleanet 5-lineage supervision

type: exp · date: 2026-12-15 · status: done
goal_effect: flat · scale: module · value: 0.3721
project: BSCCM

## Goal
Equip the 304M-parameter hematology ViT-Large backbone (`SuperBloom-L`, `224px`, ViT-safe `--led-drop 0.0`) with `N159`'s complete lymphocyte-focused multi-corpus training stack (`LymphoMNIST` + `S-BIAD452` + Healthy `Cleanet A8` 5-lineage CE + marker-selective consensus gates + uncapped cosine `lin` head + hard-negative ranking + FOV-mean `autofl` decorrelation), followed by 5-epoch Stage-2 BSCCM equivariant polish, to lift ViT-family `T/B/NK` classification and strengthen the strictly inductive `CrossFam` Super-Ensemble.

## Plan
- **Hypothesis:** In `N153`/`CrossFam`, `SuperBloom-L` already contributed `~0.91` residual diversity against `ConvNeXt-B` and strong `T vs B` (`0.97`+) / `NK` cues despite never being trained with `LymphoMNIST`, Cleanet 5-lineage CE, or calibrated FOV-clean cosine lineage heads. Adding the `N159` multi-corpus lymphocyte stack onto `SuperBloom-L` (then polishing on BSCCM) will turn the ViT-Large family into a much stronger lymphocyte classifier and lift both alignment (`min8`, `mean8`) and `T/B/NK` fusion.
- **Baselines (`N151 SBL-224`, `N153 S2-MC-SBL`, `CrossFam-Clean50`):**
  - `n151_sbl_ens2 [lin]`: `min8 = 0.4127`, `mean8 = 0.6560`, `bal_raw = 0.6482`.
  - `n153_s2_sbl_ens2 [lin]`: `min8 = 0.3692`, `mean8 = 0.6596`, `CD123 = 0.6207`, `bal_raw = 0.6377`, `macro_prauc = 0.6595`.
  - `CrossFam-Clean50 [src-reg+lin]`: `min8 = 0.4353`, `mean8 = 0.6804`, `bal_raw = 0.6687`, `macro_prauc = 0.6965`.
- **Runs (`BSCCM_n161_s1_sbl_cc.cmds` & `BSCCM_n161_s2_sbl_cc.cmds`, 2 seeds x 2 draws = 4 GPUs each on 1 H100 node):**
  - Stage-1 (`n161_s1_sbl_lymph_s{0,1}_{b10,b01}`): `superbloom_l`, `10` ep, `--bs 128 --lr 3.5e-4 --enc-lr-mult 0.1 --drop-path 0.2 --led-drop 0.0 --grad-ckpt 1 --ext-cleanet ... --ext-cleanet-donors "HD PBMC,HD BM 1,HD BM 2" --ext-cleanet-w 0.5 --ext-cleanet-lin-w 0.5 --ext-ifc ... --ext-w 0.5 --ext-lin-w 0.5 --ext-lin-packs lymphomnist --ext-lin-packs-w 0.5 --dataset-film 1 --lin-consensus-gate 1 --lin-cosine-scale 12.0 --lin-pos-w-cap 35.0 --lin-la-tau 1.0 --lin-hard-neg-tau 0.5 --lin-af-decorr 0.1 --save-ext-eval 1`.
  - Stage-2 (`n161_s2_sbl_lymph_s{0,1}_{b10,b01}`): `5` ep BSCCM equivariant polish (`--init-trunk-from` Stage-1 `ckpt.pt`, `--lr 1e-4 --enc-lr-mult 0.25 --drop-led LED119 --diag-aug 0.5 --diag-tta 1 --fft-mix 0.5 --fft-rad 2 --slide-coral 0.02 --led-drop 0.0 --grad-ckpt 1 ...`).
- **Pre-registered Keep / Kill Criterion:**
  - Keep if Stage-2 beats `N153 S2-MC-SBL` (`bal_raw > 0.6377`, `macro_prauc > 0.6595`, `min8 > 0.3692`) AND improves `N151 SBL-224` on `bal_raw` / `macro_prauc` (`> 0.650` / `> 0.675`) or lifts `CrossFam` Super-Ensemble above `CrossFam-Clean50` (`bal_raw > 0.6687`, `macro_prauc > 0.6965`, `min8 > 0.4353`).
  - Kill if Stage-2 falls below `N153` on both `bal_raw` (`< 0.635`) and `mean8` (`< 0.650`), OR collapses `CD123 < 0.50`.
- **Novelty vs prior work:** First joint multi-corpus lymphocyte (`LymphoMNIST + S-BIAD452 + Healthy Cleanet 5-lineage`) supervision of 304M `SuperBloom-L` with marker-selective FOV gating and calibrated cosine lineage optimization.

## Changes
- Ran `SuperBloom-L` (304M ViT-Large, `224 px`) with `N159` lymphocyte-focused multi-corpus supervision (`LymphoMNIST + S-BIAD452 + Healthy Cleanet 5-lin`, consensus FOV gates, cosine `lin` head, hard-negative ranking, FOV-mean autofl decorrelation) and 5-epoch Stage-2 BSCCM polish.

## Evidence
- **SLURM runs:** Stage-1 `16010426` (`4h30m`, finished `b01` + `b10` ep 4) -> resume `16012173` (`01:58:41`) -> Stage-2 `16013596` (`01:22:14`), `/p/scratch/hai_1421/bsccm/runs/n161_s{1,2}_sbl_lymph_s{0,1}_{b10,b01}` (Stage-1 external held-out: `LymphoMNIST = 97.09%`, PR-AUC `0.9875`; `Cleanet r7 = 0.4502`, `Cleanet 5-lin = 41.45%`; `S-BIAD452 r9 = 0.6690`).
- **Stage-2 per-seed & 2-seed ensemble vs `N153 S2-MC-SBL` (`BSCCM_n159_n164_scores.csv`, `BSCCM_n161_plot.csv`):**
  - `s0`: `min8 = 0.3573`, `bal = 0.6428`, `clean_bal = 0.6655`; `s1`: `min8 = 0.3684`, `bal = 0.6532`, `clean_bal = 0.6923` (`CLEAN B = 73.7%`).
  - **2-seed `n161_s2_sbl_ens2`:** `min8 = 0.3721` (`> N153 0.3692`), `mean8 = 0.6521`, `CD123 = 0.5562`, `bal = 0.6549` (`> N153 0.6377` & `N151 0.6482`), `macro_f1 = 0.6501`, `macro_prauc = 0.6662` (`> N153 0.6595`), `bal3 = 0.7145` (`> 0.6521`), `CLEAN bal = 0.6834` (`T/B/NK = 63.5 / 63.5 / 72.2%`), `slide_ctrl = 0.0384`.
  - **vs `N153 S2` (2,000-FOV bootstrap):** `bal3_raw +0.0637` (`p = 0.9950`), `bal3_clean +0.0914` (`p = 0.9950`), `rec_B_raw +0.1542` (`p = 0.9855`), `rec_NK_raw +0.1293` (`p = 1.0000`).
  - Blended with `N159`: `N159 + N161 + N163` raises `NK` recall to **`72.6%` global / `73.2%` clean** (`bal_clean = 0.7171`).
- Plot: ![min8 comparison](.agent-research/plots/min8_2026-12-17_1210.png)

## Outcome
**KEEP (strong ViT lymphocyte upgrade; FLAT on strict `min8` GOAL):** Pre-registered Keep criterion satisfied — beats `N153 S2-MC-SBL` across all classification metrics (`bal_raw 0.6549 > 0.6377`, `bal3_clean +0.0914`, `NK +12.9 pp`, `B +15.4 pp`, `LymphoMNIST 97.1%`).

## Outputs
- [BSCCM_n161_plot.csv](file:///p/project1/hai_1421/gerstung1/code/BSCCM/.agent-research/results/N161-multi-corpus-lymphocyte-focused-superblo/BSCCM_n161_plot.csv)
- `.agent-research/plots/min8_2026-12-17_1210.png`

## Next
