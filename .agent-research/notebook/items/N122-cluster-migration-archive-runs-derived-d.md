# N122 · Cluster migration: archive runs + derived data to vault, release E12 weights and all predictions to HF

type: task · date: 2026-12-08 · status: done
goal_effect: n/a · scale: ? · value: - · why: infra

## Goal
User 2026-12-08: "Finish up the work here and update the handoff, make sure everything is pushed and nothing is left behind we are
moving to a different cluster". Leave nothing irreplaceable on Helma-local storage; make the next session able to resume.

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion -->

## Changes
- All 17 pending BSCCM jobs cancelled before start (N115 1583734/35, N117 1583736, N110-B400 1583739-42, N116 1583761-66, N119
  1583840-43), one `preempt-cancel.sh` call each; `squeue` shows none. SSL 1579971 had COMPLETED (B400 ex0 encoder kept).
- n122_export_hf.py: weights-only export of the 8 E12 fine-tuned members x 2 directions (N103 ConvNeXt-B, N110 ConvNeXt-L), 6 SSL
  encoders (N103 B200, N110 L200, N110 B400; + projectors) and one tar of the predictions of ALL runs; uploaded to HF Jetzu77/BSCCM;
  HF README rows added; staging dir deleted.
- n122_vault_archive.sh (+ _extra.sh for 5 small dirs): per-group tars of the workspace to /home/vault/v181bb/v181bb10/
  bsccm_archive_2026-12-08/ (derived data, runs by item decade, env, external, models, misc_dirs). Not archived: the public Dryad
  release (BSCCM.zarr.zip, dl/) and pack/ (regenerable). n122_vault_verify.sh re-verifies groups whose inline check miscounted symlinks.
- HANDOFF_2026-12-08.md Part A refreshed (cancelled jobs, gate 7e2f21a0 findings) + Part C (where everything is, restore, resubmission).
- PR text updated for N102-N122 (PR_bsccm-work.md here; logs/ is git-ignored).

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->
HF: n122_export_hf.log -- 23 exports ok, secret scan of every config/result json clean, upload exit 0 (run with the pre-XF2 version
of the script, one uninterrupted pass). Landed check n122_hf_check.py -> n122_hf_check.csv/.log: ALL PASS -- every one of the 83 new
HF paths was downloaded and compared with its source: 28 safetensors (16 weights, 6 encoders, 6 projectors) tensor-equal to the fp32 state dicts rebuilt from ckpt.pt /
encoder_final.pt, 22 config.json equal to the rebuilt configs, 32 eval_preds/result.json sha256-equal, the predictions tar = all
871 PRED-named files under runs/ with equal sha256; the set of new HF paths == the 83 checked (HF sizes in the csv).
Vault: n122_vault_archive.log (copy of the vault archive.log), sizes n122_vault_listing.txt (18 tars, 398 GB apparent). The scripts'
inline checks miscounted symlinks (9 groups 'FAIL verify' with equal bytes) and exit 0 regardless (gate 37d5b52f XF1), so the
evidence of record is n122_vault_check.py: member set recomputed from the archive scripts' source selection, sha256 of every regular
file + every symlink target, source vs tar. Run 1 (n122_vault_check_run1.csv/.log): 16/18 PASS; misc_dirs and runs_n11x differed
ONLY in 23 wandb bookkeeping files (config.yaml, wandb-metadata.json, output.log, wandb-summary.json, one new .wandb.synced) that
the wandb sync cron rewrote at 19:40-19:41, after those groups were tarred (19:30-19:33). Both groups re-archived 19:5x; run 2
(n122_vault_check.csv/.log): ALL PASS, 18/18 groups (12 runs decades + runs_misc, derived, env, external, models, misc_dirs).
Structure (gate 783553d3 XF1/XF2, n122_vault_tarcheck.sh/.log): all 18 tars list with tar exit 0, only file/dir/symlink members,
no duplicate names. HF binding (XF4, n122_hf_inventory.py/.log): files added between the last pre-N122 HF commit 7e5f2d75 and
HEAD 3e5ed6e3 == exactly the 83 checked paths, 0 removed; the only later commit is the README.

## Outcome
<!-- on close: bin/effect.sh N122 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
DONE (infra, no GOAL effect). SUPERSEDED 2026-12-09 by the Decommission section below: the vault archive and all Helma copies are
deleted; GitHub + HF are the only copies. As of 12-08: everything not public or cheaply regenerable is on GitHub (code/records), HF (weights + all predictions)
or the vault (runs, derived data, container, external, models). Caveat: the vault is now over its SOFT space quota (quota counts
~2x the apparent size: 1236G counted vs 1048.6G soft, 2000G hard); writes still work. If it must shrink: models.tar and the public
parts of external.tar can go, or optimizer states can be stripped from the runs tars.
<!-- then (registered projects with paper/): paper.sh si-add N122  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
<!-- files in .agent-research/results/N122-slug/ + external absolute paths -->
results/N122-*/: n122_export_hf.py(.log), n122_vault_archive.sh(.out/.log), n122_vault_archive_extra.sh, n122_vault_verify.sh(.out),
n122_vault_listing.txt, PR_bsccm-work.md; checks: n122_hf_check.py(.csv/.log), n122_hf_inventory.py(.log),
n122_vault_check.py(.csv/.log, run1 csv/log), n122_vault_tarcheck.sh(.log). External: HF Jetzu77/BSCCM (ensemble_E12/, ssl_encoders/convnext_{b,l}_*,
predictions/all_runs_predictions_2026-12-08.tar, README rows); /home/vault/v181bb/v181bb10/bsccm_archive_2026-12-08/ (*.tar +
*.manifest.txt + archive.log; home_files.tar = repo working copy incl. git-ignored logs/ + ~/bsccm_deliverables + BSCCM memory, written
after the land commit, its verify line only in the vault archive.log).

## Decommission (2026-12-09)
User 2026-12-08: "delete everything related to the project from this cluster, make sure everything is stored safely in the github or
in the hf which is not reproducable". Target cluster: JURECA-DC (GitHub branch `jureca-port`). Decisions (Claude; the user declined
the question and said "go on"): HF keeps the released models; ALL encoders, the derived label/metadata files and a records bundle are
added; checkpoints of non-released runs, feature caches, the packed N054-N058 Giemsa run archives and public/regenerable data are not
kept (retrain/recompute from git + HF `result.json`; re-download public data). The derived labels were added despite the earlier
"no data on HF" note because no script writing `targets_v5cx_v10.npz` was found in git (not demonstrably reproducible).
- decommission/n122d_records.sh (+ .log): records tar (1060 files, 3.1 GB): repo `logs/`, gate verdicts/findings/handbacks (no raw
  agent transcripts), ~/bsccm_deliverables, ~/bsccm_runs, workspace agent-research-large/ logs/ scripts/ wandb/, every small run file,
  BSCCM memory notes; secret scan clean (the private-string pattern is passed at run time, never stored).
- decommission/n122d_upload.py (+ .log): 13 more encoders (`ssl_encoders/other_runs/`), `derived/bsccm_derived_2026-12-08.tar` (47 files),
  `records/bsccm_records_2026-12-08.tar`; every uploaded file downloaded again and compared with its source:
  n122d_upload_check.csv ALL PASS (35/35). Run 1 (n122d_upload_check_run1.csv, n122d_upload_run1.log) failed only the records tar: 15 wandb metadata
  files + the cron log were rewritten at 07:20 by the helma2 BSCCM wandb-sync cron after the tar was written (07:18); that cron line was
  removed on helma2 (13 -> 12 lines, backup in helma2:/tmp/crontab_backup_*), the tar rebuilt and re-verified.
- decommission/n122d_delete.sh (+ n122d_delete.log, runs only if the upload check is all True): deleted /hnvme/workspace/v181bb10-bsccm
  (1.2 T; workspace `bsccm` released, ws_list 0 entries), the vault archive bsccm_archive_2026-12-08 (398 G) and git_bundles/BSCCM.bundle,
  ~/bsccm_deliverables, ~/bsccm_runs, the HF cache of Jetzu77/BSCCM. Vault back to 402.5G/1048.6G (under soft).
- Gate review caveats (agy, PASS round 10): the records-tar check compares against n122d_records.sh's own file list (built with
  `find -type f`, so symlinks were not packed; the earlier vault check counted 13 + 57 symlinks, pointing into run dirs), and the 13
  encoder `config.json` files are checked only for `source_run`. The Helma sources are deleted, so neither check can be re-run. The
  staging manifest filelist.txt was uploaded to the HF root by mistake and deleted again (it duplicates the records tar listing).
- decommission/n122d_ignored.sh (+ .log): git-ignored repo files not yet covered (found before deleting ~/BSCCM): 137 result `.npz`
  under .agent-research/results/, plus records written after the records tar was built (07:26): logs/ and .git/gate
  verdict/findings/handback of the decommission reviews. 67 real files (53 npz + 14 text) -> HF
  `records/bsccm_records_ignored_2026-12-09.tar` (secret scan clean, re-download member-wise sha256); 84 npz were symlinks into the
  deleted workspace agent-research-large/: their targets are members of the records tar, downloaded at the HF commit 191ac576 that
  n122d_upload_check.csv verified member-wise against the sources (still the file's last commit; download sha256 == LFS sha256).
  n122d_ignored_check.csv ALL PASS 155/155. Gate round 5 (codex) FAIL XF1-XF4 (late gate records, unpinned records tar, grep error
  ignored by the scan, HANDOFF restore step) -> all fixed here. The records of the final review of this addendum are not on HF
  (they come after the upload); its verdict is in the land commit message.
- Last step, after this record is pushed and `git ls-remote` equals HEAD: `~/BSCCM` itself is deleted (not evidenced in the repo).

## Next
On the new cluster: HANDOFF_2026-12-08.md Part C (restore), then resubmit N119 first.
