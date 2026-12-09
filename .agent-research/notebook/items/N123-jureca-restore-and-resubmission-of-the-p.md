# N123 · JURECA restore and resubmission of the pre-registered N110/N115/N116/N117/N119 fine-tunes (dc-hwai, 4 runs per node)

type: task · date: 2026-12-09 · status: done
goal_effect: n/a · scale: ? · value: - · why: infra
project: BSCCM

## Goal
Continue BSCCM on JURECA-DC (FZJ, project hai_1421, partition dc-hwai: 4x H100 per node, node-exclusive, 64 cores) after the N122 cluster move, and
resubmit the 21 pre-registered, gate-passed fine-tunes unchanged: N119 (4), N110 B400 (8), N116 (6), N115 (2), N117 (1). Pre-registrations and scorers stand (HANDOFF Part C, N122).

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->

## Changes
- Code: workspace path `/hnvme/workspace/v181bb10-bsccm` -> `os.environ.get('BSCCM_WORK', <old path>)` in 48 files of `scripts/` + `bsccm/` (FAU behaviour unchanged); JURECA wrappers `scripts/jureca/{env.sh,gpu_job.sbatch,cpu_job.sbatch,pack.sbatch}` (dc-hwai: `--cpus-per-task` counts cores, max 64 per node; 4x16 for 4 single-GPU runs); `scripts/convert_cytoland.py`; `scripts/dryad_v13_files.json`.
- Scorer chain of the pending items (n110/n115/n116/n117/n119_score.py, N085 n085_score.py, N096 n096_bsccm.py, N097 n097_lineage.py, N087 codex/n087_sandbox_eval.py): FAU repo path -> `$BSCCM_REPO` (default old path), workspace -> `$BSCCM_WORK`; sibling imports repo-relative. No scoring logic changed.
- Run records: `$BSCCM_WORK/runs/*/result.json` (399, from HF `predictions/all_runs_predictions_2026-12-08.tar`) rewritten /hnvme -> /p/scratch/hai_1421/bsccm (incl. `init_ssl`, `out`), original kept as `result.fau.json` next to each. /hnvme cannot be recreated (no root), so the HANDOFF C3.2 fallback applies.
- SSL encoders: HF `ssl_encoders/*/encoder.safetensors` -> `runs/<ssl run>/encoder_final.pt` (11, map from scripts/export_hf.py + N122 n122_export_hf.py; keys unchanged, float32). No `ckpt.pt` rebuilt (would look like a resumable checkpoint).
- Resubmission: `BSCCM_resubmit_cc.sh` (this item) = the SRC/OUT/OVR triples of n110_submit_ft_B4.sh, n115/n116/n117/n119_submit.sh via N099 n099_cmd.py, packed 4 per node into `scripts/jureca/gpu_job.sbatch` (6 nodes). Dry run 2026-12-09 builds all 21 commands.

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
- Raw data: Dryad v13 `BSCCM.tar.gz` 50/50 chunks sha256-OK (`$BSCCM_WORK/dryad/fetch.log`); convert 13,709,556 entries 211.0 GB; build_index: led 9,497,643 / fluor 2,477,646 / dpc 412,941 chunks, 15,712 histology cells, 0 missing (= N001) (`$BSCCM_WORK/dryad/after_fetch.log`). Pack: job 15983870 COMPLETED in 25 min on 1 dc-hwai node (~27 core-h): 1,860 blocks (= N001), 0 missing chunks (`logs/bsccm_pack_15983870.out`); `verify_pack.py` pending: needs `bsccm_index.parquet` from the vault `derived.tar`.
- GPU smoke test job 15978385: 4x H100 visible, Cytoland + DINOv3 load offline on a compute node.
- Derived data: after the N122 decommission (59e5209; vault deleted) from HF `derived/bsccm_derived_2026-12-08.tar` (47 files) into `$BSCCM_WORK`. The rebuilt `bsccm_zip_index.npz` + `_zarrmeta.json` are IDENTICAL to the FAU copies (all 10 arrays `np.array_equal`; FAU copies kept in `$BSCCM_WORK/derived_ref/`).
- `scripts/verify_pack.py` on the rebuilt pack: 0 mismatching arrays (300 cells x 30 arrays + 60 histology), 0 all-zero BF rows, 0 all-zero hist rows (= N001).
- Score reproduction from the restored predictions + ported scorers: N085 `n085_score.py` E8 GOAL .6967 (b10 .7066, b01 .6869, MM3 .7856), N053 .6862 -> identical to the FAU record; N110 `n110_score.py --interim` E12 .70084 incl. bootstrap CIs and the init_ssl provenance check; regenerated interim CSVs differ from the committed ones by max |diff| 9.3e-11 (numpy float noise), committed files restored.
- Submitted 2026-12-09 (`jobs.txt`): 15984133 N119 x4; 15984134 N110 B400 b10 x4; 15984135 N110 B400 b01 x4; 15984136 N116 x4; 15984137 N116 x2 + N115 x2; 15984138 N117 x1.

ALL 6 jobs COMPLETED exit 0 (sacct / wait-job.sh: 15984133 35:55, 15984134 24:31, 15984135, 15984136 34:40, 15984137, 15984138);
21/21 runs wrote eval_preds.npz + result.json; scorers run 2026-12-09: N119 KILL, N117 screen PASS, N115 KILL, N116 FLAT, N110 IMPROVED (E14 .70325).

## Outcome
<!-- on close: bin/effect.sh N123 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
DONE (infra): restore verified (E8/E12 reproduce exactly) and all pre-registered fine-tunes run on JURECA dc-hwai; ~6 node-h.
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N123 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N123-slug/ + external absolute paths -->

## Next
