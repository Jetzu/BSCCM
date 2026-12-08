# bsccm-work -> bsccm-data-model: N102-N122 (ConvNeXt-B/L members, E12 .70084; N113 review portfolio; alignment audits; cluster migration)

Supersedes the N102-N109 PR text of 2026-12-08 08:44 (`logs/PR_bsccm-work.md`, git-ignored). Open and merge by hand; never auto-merged.

## Changes
- Records N102-N122 + KNOWLEDGE K047-K051, each landed after other-family gate review (last full PASS 7e2f21a084f8ae85 + N122 delta).
- N103 ConvNeXt-B members (E10 .6993) and N110 ConvNeXt-L members: E12 = .70084, all-19 = .70169 (+.0050 vs the E8 record, paired CI
  [+.0011, +.0096]); both below the .7021 record bar -> no new record. N111/N112 seeds FLAT. N114 stacker KILL, N120 worse, N118/N121
  label-side alignment closed (registration not the lever; tight-aperture QC FAIL 2/4 under the pre-registered rule).
- `scripts/train_ssl_lf.py --init-from PATH`: weights-only SSL warm start (rows-equality leakage guard, SIGReg only, out of the resume
  config) + `tests/test_train_ssl_lf.py` InitFromTest.
- `scripts/train_lf.py`, all default-off, single-source plain fine-tunes only (guards refuse combinations):
  `--holdout-split` (N114), `--train-rows` (N116), `--dsu/--dsu-stages` + `bsccm/dsu.py` (N115), `--rnc` + `bsccm/rnc.py` (N119);
  `tests/test_dsu.py` (7 tests), `tests/test_rnc.py` (5 tests).
- `scripts/train_lf.py --drop-led ...,PHASE` (N104); `scripts/export_hf.py` group `students` (N108).
- `scripts/wandb_sync_cron.sh` also syncs `runs/*/wandb`.
- N122: HF Jetzu77/BSCCM gains `ensemble_E12/`, six SSL encoders and `predictions/all_runs_predictions_2026-12-08.tar`; the full
  workspace minus public/regenerable data is archived to the vault (`n122_*.sh`).

## Pipelines touched (exact command, exit status)
| Pipeline | Command | Where | Exit |
|---|---|---|---|
| train_lf.py `--drop-led ...,PHASE` | `sbatch n104_train.sbatch` (SRC=n085_cnxs120_plain_s0_b10 / n083_cnxs120_s0_b01, DROP=Brightfield,DPC_Bottom,DPC_Left,DPC_Right,DPC_Top,LED119,PHASE, OUT=n104_vdfn_b10 / n104_vdfn_b01), jobs 1545553 / 1545554 | GPU | COMPLETED 0:0 / 0:0 |
| train_lf.py ConvNeXt-B fine-tunes | `bash n103_submit_ft.sh`, jobs 1566955-1566962 | GPU | all COMPLETED 0:0 |
| train_ssl_lf.py ConvNeXt-L SSL | N110 jobs 1567256 / 1567257 (preempt chains, resumed to completion; encoders exist) | GPU | chains completed (sacct shows the PREEMPTED links) |
| train_ssl_lf.py `--init-from` (B400) | N110 jobs 1579971 / 1579972 | GPU | COMPLETED 0:0 / 0:0 |
| train_lf.py ConvNeXt-L fine-tunes | `bash n110_submit_ft_L.sh`, jobs 1579074-1579081; N111/N112 seeds 1579979-82, 1580544-50, 1581047 | GPU | all COMPLETED 0:0 (1580543 NODE_FAIL, rerun as 1581047 COMPLETED) |
| train_lf.py `--holdout-split 2` | N114 jobs 1583732 / 1583733 | GPU | COMPLETED 0:0 / 0:0 |
| train_lf.py `--dump-train-preds` (existing option) | N116 dumps 1583737 / 1583738 | GPU | COMPLETED 0:0 / 0:0 |
| train_lf.py `--train-rows` | N116 specialists 1583761-66 | GPU | **NOT RUN** (cancelled before start, cluster move) |
| train_lf.py `--dsu` | N115 jobs 1583734 / 35 | GPU | **NOT RUN** (cancelled before start) |
| train_lf.py `--rnc` | N119 jobs 1583840-43 | GPU | **NOT RUN** (cancelled before start) |
| train_lf.py `w_cls=0` (existing option) | N117 `./n117_submit.sh`, job 1583736 | GPU | **NOT RUN** (cancelled before start) |
| train_lf.py ConvNeXt-B from the B400 encoders | `n110_submit_ft_B4.sh`: b01 jobs 1583739-42; b10 lines never submitted | GPU | **NOT RUN** (b01 cancelled before start) |
| export_hf.py students | `python -I scripts/export_hf.py <stage> students` | CPU | 0 |
| N122 export + upload | `python -I n122_export_hf.py <stage>` + `upload_folder` | CPU | 0 (83 files, sizes verified on HF) |

GPU-only for training: CNN training clearly profits from GPU; CPU training is not meaningful at this scale. Export/scoring are CPU-only.

**Merge status by the PR rule: BLOCKED** for `--train-rows`, `--dsu` and `--rnc` until N116/N115/N119 have run to completion (resubmit on the
new cluster, HANDOFF_2026-12-08.md Part C). All three are default-off. `--dsu` is unit-tested (tests/test_dsu.py) and `--rnc`'s loss/heads
(tests/test_rnc.py); `--train-rows` has no unit test (only its argument guards were gate-reviewed). The end-to-end run is what is missing. The other rows list what ran to completion; N117 and the B400 fine-tunes use no new code
path (existing options, new encoder files) and are listed for completeness.
