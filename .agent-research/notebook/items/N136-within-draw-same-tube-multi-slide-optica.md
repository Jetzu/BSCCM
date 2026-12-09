# N136 · Within-draw same-tube multi-slide optical invariance (latent CORAL + cross-slide 2D-FFT style mixing) and Horvitz-Thompson tail-stratified batching (3 seeds)

type: exp · date: 2026-12-09 · status: done
goal_effect: flat · scale: paradigm · value: 0.3938
project: BSCCM

## Goal
Eliminate slide-level optical nuisance using exact same-blood-tube aliquots within each BSCCM training draw (zero biological shift, zero per-slide heads that eat markers) while slashing rare-positive tail gradient variance (`CD123`, `CD19`) via unbiased Horvitz-Thompson importance-weighted tail stratification (N133 review portfolio #3).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 before any N136 code or GPU job (review N133 portfolio, paradigm).

### Hypothesis & Mechanism
1. **Exact within-draw multi-slide optical invariance (Outsider Idea 3):** Within a single BSCCM blood draw (`b == src_draw`), all 8+ single-antibody slides are aliquots of the **exact same donor blood tube** (zero biological composition shift — unlike cross-draw DANN K018). Any difference in the shared 1024-d latent distribution `p(h | slide = s)` across source-draw slides is 100% optical/slide nuisance!
   - **Multi-slide latent CORAL (`--slide-coral 0.1`):** within each training batch, penalize per-slide mean and per-channel variance deviation from the batch pooled latent (`mean_s ||mu_s - mu_all||^2 + ||sd_s - sd_all||^2` over slides with `>= 8` cells). Zero per-slide heads/FiLM, so it CANNOT absorb markers (unlike N128 K058).
   - **Cross-slide low-frequency 2D-FFT optical style mixing (`--fft-mix 0.5`, `--fft-rad 12`):** for 50% of training cells, compute `rfft2` on the normalized 24-ch LF stack and blend (`alpha ~ U(0, 0.5)`) the low-frequency amplitude spectrum (`r <= 12`, illumination/flat-field style; phase and high-frequency cell chromatin/granules untouched!) with a random cell from a DIFFERENT slide of the SAME training draw.
2. **Unbiased Horvitz-Thompson tail-stratified batching (`--ht-tail 4`, Red-Team Alt 3):**
   - Identify source-draw upper-tail cells (`y > q98` on each of the 8 single markers, strictly on `tr`!).
   - Oversample upper-tail cells `4x` per epoch AND scale their MSE loss weight by exact inverse inclusion probability `1 / 4 = 0.25` (100% mathematically unbiased MSE, 4-8x lower gradient variance on rare `CD123+` pDC/basophils and `CD19+` B cells).
3. **Weight EMA (`--ema 0.995`)** + **3 seeds (`s0, s1, s2`) x 2 directions** (`--w-cls 0` on `b01` per K056), paired against the EXACT same 3-seed `ConvNeXt-B400` plain control (`ctrl_b400_3s` from N134).

### Pre-registered Verdict Rules
- **PRIMARY:** 3-seed mean `min8(N136) > .411` (`GOAL.md` bar) AND `mean8(N136) >= mean8(ctrl_b400_3s) + .005` AND (`CD123(N136) >= CD123(ctrl_b400_3s) + .025` OR `CD123` 3-seed SD reduced by `>= 40%`).
- **Secondary:** 3-seed ensemble of N136, `Plain-5 + N136`, `E14-wcls0 + N136`, `N134 + N136`, per-marker deltas, and within-FOV `r`.
- **Kill:** 3-seed `mean8(N136) <= mean8(ctrl_b400_3s)` AND `CD123(N136) <= CD123(ctrl_b400_3s)`.
- **Compute:** 6 runs (3 seeds x 2 dirs) on 2 `dc-hwai` nodes (bundled cleanly with N134 / control s2 across 3 nodes = 14 runs total; ~3 GPU-h for N136).
- **Novelty:** First same-blood-tube multi-slide latent CORAL + cross-slide 2D-FFT optical style mixing + unbiased Horvitz-Thompson tail stratification in BSCCM.

## Changes
- Implemented `slide_coral_loss` (HT-weighted), `fft_style_mix`, `compute_ht_tail_mask`, and `HorvitzThompsonTailSampler` in `bsccm/n133_portfolio.py`; wired `--slide-coral`, `--fft-mix`, `--fft-rad`, `--ht-tail` into `scripts/train_lf.py`; unit-tested in `tests/test_BSCCM_n134_n136_cc.py` (commit `378d8f0`).
- Pre-launch linear slide-ID probe on source-draw OOF 8-marker predictions (`n114_cnxl_plain_s0_ho2_{b10,b01}/oof_preds.npz`) confirmed above-chance slide leakage across same-blood-tube aliquots in both draws (`b10`: `14.5%` vs `13.0%` chance across 12 slides; `b01`: `19.5%` vs `17.3%` across 10 slides).
- Ran 3 seeds (`s0, s1, s2`) x 2 directions (`b10, b01`) of `ConvNeXt-B400` plain MSE + `--slide-coral 0.1 --fft-mix 0.5 --fft-rad 12 --ht-tail 4 --ema 0.995` on `dc-hwai` (`15988489` 30m03s, `15988490` 29m02s; all exit 0:0).

## Evidence
- Scored via `.agent-research/results/N136-within-draw-same-tube-multi-slide-optica/BSCCM_score_n136_cc.py` (`BSCCM_n136_scores.csv`, `BSCCM_n136_seeds.csv`, plot `.agent-research/plots/per-marker-r_2026-12-09_2105-2.png`):
  - **Paired 3-seed plain control (`ctrl_b400_3s`):** `min8 0.4096 +- 0.0243`, `mean8 0.6602 +- 0.0011`, `GOAL 0.6888 +- 0.0010`, `CD123 0.6075 +- 0.0287`.
  - **N136 3-seed (`n136_slideinv_3s`):** `min8 0.3938 +- 0.0093` (`-0.0158` vs ctrl; `CD19` SD reduced 2.6x), `mean8 0.6397 +- 0.0049` (`-0.0205`), `GOAL 0.6723 +- 0.0033` (`-0.0165`), `CD123 0.5320 +- 0.0296` (`-0.0755`, SD `-3.1%`). **Pre-registered PRIMARY -> KILL.**
  - **Root cause & diversity finding:** `fft_rad = 12` on 128x128 crops mixes wavelengths `>= 10.7 px` (~cell/nuclear diameter), blurring single-cell morphology across random cells from other slides and hurting single-model accuracy (`-0.020` mean8). Yet the resulting models have the **lowest residual correlation vs `E14-wcls0` of any ConvNeXt-B400 member (`0.916-0.925` vs control `0.941`, N134 `0.963`)**, so adding `n136_ens3` lifts every ensemble:
    - `E14-wcls0 + n136_ens3`: `GOAL 0.7081` (highest legacy GOAL ever), `min8 0.3968` (`+0.0060`), `mean8 0.6780`, `CD3 0.8002` (3 markers >= 0.80!).
    - `Plain-5 + n136_ens3`: `min8 0.4246` (`+0.0051`), `mean8 0.6800`, `CD3 0.8018`.
    - `Plain-5 + n134 + n136`: **`min8 0.4260`** (`+0.0500` over `GOAL.md best 0.376`), **`mean8 0.6806`**, `wf_mean8 0.7285`, `GOAL 0.7079`, `CD3 0.8018` (`3/8 >= 0.80`).

## Outcome
**KILL / FLAT** on pre-registered single-model PRIMARY (`3-seed min8 = 0.3938` vs `ctrl_3s 0.4096`, within noise of `GOAL.md best 0.376`; see `.agent-research/plots/per-marker-r_2026-12-09_2105-2.png`). Strong ensemble diversity (`resid_r 0.916-0.925`) pushes `E14-wcls0 + n136_ens3` to `GOAL 0.7081` and `Plain-5 + n134 + n136` to `min8 0.4260 / mean8 0.6806 / 3 markers >= 0.80`.

## Outputs
- `bsccm/n133_portfolio.py`, `scripts/train_lf.py`, `tests/test_BSCCM_n134_n136_cc.py`
- `.agent-research/results/N136-within-draw-same-tube-multi-slide-optica/BSCCM_n136_{s01,s2_ema}_cc.cmds`
- `.agent-research/results/N136-within-draw-same-tube-multi-slide-optica/BSCCM_score_n136_cc.py`
- `.agent-research/results/N136-within-draw-same-tube-multi-slide-optica/BSCCM_n136_{scores,per_marker,seeds,plot}.csv`
- `.agent-research/plots/per-marker-r_2026-12-09_2105-2.png`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n136_b400_slideinv_s{0,1,2}_{b10,b01}`

## Next
Keep `fft_rad` <= 2 (true flat-field illumination only, never cell-size frequencies) or separate gentle `slide_coral` from `fft_mix` if revisiting optical invariance; evaluate `N129` multi-corpus SSL and source-OOF ensemble selection next.
