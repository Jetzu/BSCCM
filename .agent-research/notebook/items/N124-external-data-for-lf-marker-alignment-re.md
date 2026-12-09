# N124 · External data for LF-marker alignment: re-acquire S-BIAD452 (ImageStream, 9 markers per cell) and BSCCM-coherent (566 single-LED), refresh the public-data scout

type: task · date: 2026-12-09 · status: done
goal_effect: n/a · scale: ? · value: - · why: infra
project: BSCCM

## Goal

## Plan
<!-- exp: hypothesis + expected result · several changes allowed · baseline = current best · kill criterion · novelty: what is new vs prior work (a mere replication: warn the user unless the project declares `replication`) -->

## Changes

## Evidence
<!-- exp: each run = job id, config, seed, output dir · results vs baseline -->

ACQUIRED 2026-12-09 into /p/scratch/hai_1421/bsccm/external/ (login node; scripts in results/N124-*/):
- S-BIAD452 (ImageStream, 3 donors / 5 samples, 9 markers per cell): 11 zarr.zip (EBI serves '*.zarr' dirs as zips; each `unzip -tq` OK,
  .ok markers), IDEAS .fcs + .daf, features.parquet 4,062,763,458 B (= listing); fetch_zarr_retry.log. Packed by N128 (274,050 cells).
- Cleanet (Zenodo 15726118, CC-BY-4.0; BD FACSDiscover A8, 26 markers + LightLoss/FSC/SSC image features per event): all 18 files md5-verified
  against the Zenodo API (fetch_new_external.log, cleanet/*.ok). Used by N127, N131.
- S-BIAD505 (Zeiss CD7 whole blood, BF/oblique/phase-gradient + DAPI/CD45/CD3/CD4/CD8/CD19/Siglec-8): Experiment-800.czi 27,501,581,640 B
  (= server content-length after resume; the first pass only checked non-empty -> fixed) + filelists A-D.
- BSCCM-coherent (Dryad v13 chunks, sha256 via scripts/fetch.py): fetch_n124.log rc=0.
- Scout refresh: data_scout_1209.md (Cleanet, S-BIAD505, ghost cytometry, Cebinelli .cvw, Remoscope, Blood Cell Painting, FR-FCM-Z2XA);
  lit_crossdonor adds BBBC045 (13 donors, CC0; not downloaded).

## Outcome
<!-- on close: bin/effect.sh N124 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
DONE (infra): four external datasets acquired and verified; consumers N127, N128, N131 (N129 pending S-BIAD505 segmentation).
<!-- then (registered projects with paper/): an `exp` that tried something NEW owes paper.sh si-add N124 (SI entry, <= 1 page, one figure; state.sh lists "SI DUE");
     a follow-up test of a hypothesis that has an entry: header line `si: merge N###` (small edit there), other item types: no entry (`si: yes` to opt in) -->

## Outputs
<!-- files in .agent-research/results/N124-slug/ + external absolute paths -->

## Next
