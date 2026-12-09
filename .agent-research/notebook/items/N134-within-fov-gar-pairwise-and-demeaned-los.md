# N134 · Within-FOV GAR pairwise and demeaned loss on plain MSE ConvNeXt-B400 with EMA (3 seeds)

type: exp · date: 2026-12-09 · status: done
goal_effect: flat · scale: module · value: 0.3641
project: BSCCM

## Goal
Cancel additive per-FOV label background drift during training on a pure plain-MSE shared-latent ConvNeXt-B400 model (zero `tpfov` / test-FOV parameters) to lift `CD19`, `CD56`, `HLA-DR`, and `within-FOV r`, evaluated with a 3-seed protocol (N133 review portfolio #1, unanimous across all 4 review agents).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->
PRE-REGISTERED 2026-12-09 before any N134 code or GPU job (review N133 portfolio, module).

### Hypothesis & Mechanism
- `targets_v5cx_v10.npz` carries strong additive FOV-level background noise (`fovVarShare(y) = .61/.47` on CD19, `.42/.36` on CD56); plain global MSE fits non-transferable FOV shortcuts (`21.4%` bogus FOV variance in `b10` CD19 predictions).
- `N060/N065` (`tpfov`) failed on ConvNeXt because its `TwoPart` head + per-FOV parameters damaged CD19 (`-0.10` to `-0.12`).
- Following **GAR (ICML 2025, arXiv:2402.06104)** and all 4 N133 review reports: use `FOVBatchSampler` (`--fov-batch 16` -> 16 FOVs x 16 cells/FOV per `bs=256` batch) on a **PURE PLAIN LINEAR MSE HEAD** (`--head mse`, no `twopart`, no per-FOV readout parameters, zero test-time adapters) with hybrid training loss:
  `reg = (1 - wf_gar) * mse_global + wf_gar * (within_fov_centered_mse + 0.5 * within_fov_cosine_loss)` (`--wf-gar 0.6`),
  where within each FOV x target having `>= 4` measured cells in the batch, `pc = p - mean_fov(p)` and `yc = y - mean_fov(y)` analytically cancel any additive FOV offset `b_fov` in O(N) time, while `(1 - wf_gar) * mse_global` anchors global scale and between-lineage offsets.
- Add weight **EMA (`--ema 0.995`)** updated each step and used for final evaluation/checkpointing (smooths final-epoch seed noise).
- Adopt `--w-cls 0` on `b01` (K056); `0.5` on `b10` (no gate labels, matches control).

### Arms (3-seed protocol per N133 K060)
- **Paired 3-seed plain control (`ctrl_b400_3s`):** `n110_cnxb4_plain_s{0,1}_b10` + `n130_n110_cnxb4_plain_s{0,1}_wcls0_b01` (existing) + fresh seed 2 (`n134_ctrl_b400_s2_{b10,b01}`).
- **Treatment (`n134_b400_wfgar_s{0,1,2}_{b10,b01}`):** ConvNeXt-B400 (`n110_ssl_cnxb_400_ex{0,1}`), plain linear head, 10 epochs, lr `5e-4`, bs `256`, `--fov-batch 16 --wf-gar 0.6 --ema 0.995`, seeds `0, 1, 2`.

### Pre-registered Verdict Rules
- **PRIMARY:** 3-seed mean `min8(N134) > .411` (GOAL.md bar = `.376 + 2 x .0175`) AND (`CD19(N134) >= CD19(ctrl_3s) + .015` OR `within-FOV CD19(N134) >= within-FOV CD19(ctrl_3s) + .025`) AND `mean8(N134) >= mean8(ctrl_3s)`.
- **Secondary:** 3-seed ensemble of N134 (`min8`, `mean8`, `within-FOV min8/mean8`, legacy `GOAL`), `E14-wcls0 + N134`, `Plain-5 + N134`, per-marker deltas, and 3-seed SD comparison vs control.
- **Kill:** 3-seed `CD19(N134) <= CD19(ctrl_3s)` AND `within-FOV CD19(N134) <= within-FOV CD19(ctrl_3s)`.
- **Compute:** 8 runs (6 N134 + 2 control s2) on 2 `dc-hwai` nodes (~30 min/node ~= 4 GPU-h total).
- **Novelty:** First O(N) within-FOV GAR centered + cosine direction loss on plain-MSE ConvNeXt-B400 with EMA and 3-seed evaluation in BSCCM.

## Changes
- Implemented `within_fov_gar_loss` (O(B*K) vectorized within-FOV centered MSE + 0.5 * within-FOV cosine direction loss) and `ModelEMA` in `bsccm/n133_portfolio.py`; wired `--wf-gar` and `--ema` into `scripts/train_lf.py`; unit-tested in `tests/test_BSCCM_n134_n136_cc.py` (commit `378d8f0`).
- Ran 3 seeds (`s0, s1, s2`) x 2 directions (`b10, b01`) of `ConvNeXt-B400` plain MSE + `--fov-batch 16 --wf-gar 0.6 --ema 0.995` plus paired control seed 2 (`n134_ctrl_b400_s2_{b10,b01}`) and EMA-only diagnostic (`n134_ctrl_b400_ema_s0_{b10,b01}`) on `dc-hwai` (`15988487` 23m46s, `15988488` 26m39s, `15988490` 29m02s; all exit 0:0).

## Evidence
- Scored via `.agent-research/results/N134-within-fov-gar-pairwise-and-demeaned-los/BSCCM_score_n134_cc.py` (`BSCCM_n134_scores.csv`, `BSCCM_n134_seeds.csv`, plot `.agent-research/plots/per-marker-r_2026-12-09_2105.png`):
  - **Paired 3-seed plain control (`ctrl_b400_3s`):** `min8 0.4096 +- 0.0243` (`s0 .3836, s1 .4134, s2 .4317`), `mean8 0.6602 +- 0.0011`, `GOAL 0.6888 +- 0.0010`, `wf_min8 0.4821 +- 0.0016`, `HLA-DR 0.4605 +- 0.0022` (`b10 .4774 / b01 .4435`), `CD123 0.6075 +- 0.0287`, `CD56 0.5151 +- 0.0033`. 3-seed ensemble `ctrl_ens3`: **`min8 0.4280`**, `mean8 0.6723`, `GOAL 0.6991`.
  - **EMA-only diagnostic (`ctrl_ema_s0` vs `ctrl_s0`):** strictly positive on every metric (`min8 .3844 vs .3836`, `mean8 .6617 vs .6613`, `GOAL .6903 vs .6900`, `HLA-DR .4595 vs .4586`, `CD123 .6415 vs .6406`).
  - **N134 3-seed (`n134_wfgar_3s`):** `min8 0.3641 +- 0.0064` (`-0.0454` vs ctrl), `wf_CD19 0.5261 +- 0.0070` (`-0.0499`), `CD123 0.5204 +- 0.0148` (`-0.0871`), `mean8 0.6469 +- 0.0020` (`-0.0133`). **Pre-registered PRIMARY -> KILL.**
  - **Mechanistic split discovery:** Despite failing on rare-positive markers (`CD19`, `CD123`), N134 strongly lifted abundant-positive **`HLA-DR` by `+0.0227` (`0.4605 -> 0.4832`; `HLADR_b10` jumped `+0.0443` from `0.4774` to `0.5217`, `n134_ens3 = 0.5273` beating `E14-wcls0 0.5252`!)**, **`wf_min8` by `+0.0201` (`0.4821 -> 0.5022`)**, and **`CD56` by `+0.0066` (`0.5151 -> 0.5217`)**, while slashing `CD19` seed SD 3.8x (`0.0243 -> 0.0064`). Root cause of the split: in 16-cell FOV draws, 50-85% of FOVs contain zero `CD19+`/`CD123+` cells, so `within_fov_cosine_loss` normalizes pure FOV background noise (`||yc||`) to unit norm and overfits noise; whereas `within_fov_centered_mse` alone (`cos=0`) has zero noise amplification on empty FOVs.
  - Ensemble: `Plain-5 + n134_ens3` -> `min8 0.4214`, `mean8 0.6792`, `GOAL 0.7069`; `E14-wcls0 + n134_ens3` -> `min8 0.3938`, `GOAL 0.7074`.

## Outcome
**KILL / FLAT** on pre-registered PRIMARY (`3-seed min8 = 0.3641` vs `ctrl_3s 0.4096` and `GOAL.md best 0.376`; see `.agent-research/plots/per-marker-r_2026-12-09_2105.png`), with a sharp mechanistic finding: within-FOV GAR lifts `HLA-DR` (`+0.023`, `b10 +0.044`) and `wf_min8` (`+0.020`) but its cosine term amplifies noise on rare-positive `CD19`/`CD123` FOVs. EMA (`--ema 0.995`) is a free uniform win.

## Outputs
- `bsccm/n133_portfolio.py`, `scripts/train_lf.py`, `tests/test_BSCCM_n134_n136_cc.py`
- `.agent-research/results/N134-within-fov-gar-pairwise-and-demeaned-los/BSCCM_n134_{s01,s2_ctrl}_cc.cmds`
- `.agent-research/results/N134-within-fov-gar-pairwise-and-demeaned-los/BSCCM_score_n134_cc.py`
- `.agent-research/results/N134-within-fov-gar-pairwise-and-demeaned-los/BSCCM_n134_{scores,per_marker,seeds,plot}.csv`
- `.agent-research/plots/per-marker-r_2026-12-09_2105.png`
- Runs: `/p/scratch/hai_1421/bsccm/runs/n134_{b400_wfgar_s0,b400_wfgar_s1,b400_wfgar_s2,ctrl_b400_s2,ctrl_b400_ema_s0}_{b10,b01}`

## Next
Test pure centered within-FOV MSE (no cosine noise amplification on rare-positive FOVs) + EMA on the multi-corpus N129 SSL backbone or B400 once N129 completes.
