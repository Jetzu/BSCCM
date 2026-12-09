# N134 · Within-FOV GAR pairwise and demeaned loss on plain MSE ConvNeXt-B400 with EMA (3 seeds)

type: exp · date: 2026-12-09 · status: open
goal_effect: pending · scale: module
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

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

## Outcome
<!-- on close: bin/effect.sh N134 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->

## Outputs
<!-- files in .agent-research/results/N134-slug/ + external absolute paths -->

## Next
