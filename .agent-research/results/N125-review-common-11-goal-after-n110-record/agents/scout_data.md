# Public datasets that pair label-free images with per-cell markers, for BSCCM (scouted 2026-12-09)

I found **two strong new candidates**:
- **Cleanet (Zenodo 15726118).** BD FACSDiscover A8 single-cell images with a 26-marker panel. It measures 7 of BSCCM's 8 markers on the same cells.
- **S-BIAD505.** A Zeiss CellDiscoverer 7 whole-blood set with brightfield, oblique and phase-gradient channels plus CD45, CD3 and CD4/CD8/CD19/Siglec-8. It is the closest modality match to BSCCM.

I also resolved the two items you asked me to recheck:
- **Cebinelli.** Two of the six deposits do hold raw BD CellView `.cvw` image files.
- **DeepIFC.** Still no public data.

Everything below was checked first-hand through repository APIs or pages, except where marked [unverified]. For Cleanet I read FCS headers and the zip file index through small byte-range requests (under 2 MB in total). Nothing large was downloaded.

---

## A. Single cells with a label-free image and per-cell protein measurements (ranked)

### 1. Cleanet imaging-cytometry data (Ionita, Rezk, Shwetank, McKeague; Penn) — NEW, high priority
- **URLs:**
  - https://zenodo.org/records/15726118 (HTTP 200, published 2025-06-24)
  - Paper: Cytometry A 2025, doi 10.1002/cyto.a.24961; bioRxiv 10.1101/2025.01.09.632259
- **What one cell contains:**
  - From the FCS header of `HD PBMC.fcs`:
    - Instrument: FACSDiscover A8, 433 parameters.
    - Scatter and light-loss signals: FSC, SSC (Violet), LightLoss (Imaging), SSC (Imaging), LightLoss (Violet).
    - About 33 CellView image-derived features for the LightLoss, FSC and SSC images: size, eccentricity, moments, diffusivity, Delta CoM, and others.
    - Full spectral raw channels, plus unmixed marker values.
  - The image zips contain one multi-page TIFF per event. I parsed one: 6 pages, 104×65 px, float32.
  - The 6 channels are probably LightLoss, FSC and SSC images plus 3 fluorescence imaging bands (535/600/790 nm). That mapping is inferred from BD's S8 bead record (Zenodo 20937605) [unverified for these files].
- **Markers, all on the same cell (unmixed):**
  - CD3, CD4, CD8, CD14, CD19, CD20, CD25, CD27, CD33, CD34, CD38, CD45, CD45RA, CD56, CD95, CD117, CD123, CCR7, CTLA-4, EOMES, FOXP3, HLA-DR, Ki-67, PD-1, T-bet, TIGIT, plus viability.
  - Overlap with BSCCM: **7 of 8 targets (all except CD16)**, including the weak targets CD19, HLA-DR and CD56.
- **Cells and donors:**
  - 7 A8 samples: 1 healthy-donor PBMC (526,772 events), 2 healthy bone marrow (HD BM 1 has 374,365 events) and 4 AML bone marrow (AML BM 1 has 1,063,695 events).
  - Images exist only for a subset. The HD PBMC zip holds 7,859 TIFFs with event IDs up to about 10,000, so expect roughly 5–10k imaged cells per sample [image count per sample other than HD PBMC unverified].
  - Some A8 and ImageStream images are annotated as singlet or doublet.
  - Also included: 2 Amnis ImageStream FCS files (Ritux, No ab; 86 parameters).
- **Size:** 17.63 GB total. HD PBMC is 0.91 GB of FCS plus 1.19 GB of images.
- **Licence:** "cc-by-4.0" (Zenodo API). **Access:** open.
- **Verdict:** The best public source of image-to-multimarker pairs on leukocytes that I found.
  - Use it as a multi-task fine-tuning and benchmark set for CD19, HLA-DR, CD56 and CD123.
  - The 500k+ FCS events with scatter-image features double as a joint-marker prior.
- **Modality gap:** large. Images are low-resolution flow images (about 104×65 px) with light-loss, i.e. brightfield-like, and side-scatter, i.e. darkfield-like, contrast. That is not LED-array microscopy, and the BM/AML samples are not peripheral blood.
- **Caveat:** linking TIFF filename to FCS event (`HD PBMC_00006446.tiff` to event 6446) is presumed [unverified].

### 2. S-BIAD505: confocal/widefield microscopy of human whole blood (Lippeveld/Filby, VIB-UGent/Newcastle) — NEW to the list, closest modality to BSCCM
- **URL:** https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD505 (HTTP 200, released 2022-10-16)
- **What one image contains:**
  - Zeiss CellDiscoverer 7, 7 channels × 3 z-planes, 1144×1144 px fields.
  - Channels: DAPI, eGFP, PE, APC, **brightfield, oblique, phase-gradient contrast**.
  - Leukocytes from whole blood; 5 wells × 25 positions per panel.
- **Markers, jointly per cell:** DAPI + CD45 + one of:
  - A: CD3 + CD4
  - B: CD3 + CD8
  - C: CD3 + CD19
  - D: Siglec-8 + CD4
- **Cells and donors:** not stated [unverified]. Analysed with SCIP software.
- **Size:** a single file, `Experiment-800.czi`, 26 GB, plus filelist TSVs mapping panel, well and position.
- **Licence:** none stated on the record (old BioImages v3 template). Probably the BIA default [unverified]. **Access:** open via EBI FTP/HTTP.
- **Verdict:** Best match for a microscope label-free to marker task. Oblique and phase-gradient contrast are physically close to BSCCM's asymmetric LED / DPC channels. It directly supervises CD19 (BSCCM's weakest target) and CD3/CD45, and could be used for fine-tuning or as an external test set.
- **Gap:** different optics, magnification and pixel size; cells must be segmented from fields; few markers; small donor count [unverified].

### 3. "In silico-labeled ghost cytometry" dataset (Ugawa et al., eLife 2021) — NEW lead
- **URLs:**
  - https://zenodo.org/records/5656641 (HTTP 200)
  - Data statement in PMC8691837: "All original measurement data and codes for analysis are deposited in Zenodo (doi:10.5281/zenodo.5656641)"
- **What one cell contains:** label-free ghost-motion-imaging 1-D temporal waveforms (dGMI, fsGMI, bsGMI, ssGMI, bfGMI) plus FSC/BSC. These are not reconstructed images.
- **Markers:** CD45, CD123, CD14, CD16 and CD34 on peripheral WBCs (spiked with CD34+ HSPCs). Per-cell fluorescence intensities are likely included, since the models were trained to predict labels [file contents unverified].
- **Donors:** 2 healthy donors. Classes: neutrophils, lymphocytes, monocytes, eosinophils, basophils, HSPC.
- **Size:** `WBC.zip` is 81.2 GB; 88.98 GB total. **Licence:** "cc-by-4.0". **Access:** open.
- **Verdict:** A label-free-to-marker set that includes **granulocytes, CD16 and CD123**. Useful for a joint-prior or illumination-physics study, but the modality gap is very large (no images). Low priority for image pretraining.
- **Related Zenodo records (same group, verified):**
  - 10246451 — ALL/AML ghost cytometry, 0.28 GB, no licence stated.
  - 8401595 — cell-therapy manufacturing, 8.7 GB.
  - 1253999 — original Ghost Cytometry, cc-by-4.0.

### 4. Cebinelli et al., BD FACSDiscover A8 PD-1/PD-L1 panel (Mendeley) — UPDATE to the known entry
I listed the files through the Mendeley public API (`/public-api/datasets/<id>`). The deposit is two series ("x_of_4" and "x_of_6"), all CC BY 4.0, all by G. Cebinelli:

| Mendeley ID | Part | Contents | Size |
|---|---|---|---|
| rhjd7kg5by v2 | 1_of_4 | 115 FCS (titration-style names: 0.156.fcs, 1_160.fcs, …) | 10.4 GB |
| s7vgdkx5dg v2 | 2_of_4 | FMO_PDL1, G_FMI, G_FMO_PD1 `_FS.fcs` | 7.9 GB |
| 9hd3xs3rtz v2 | 3_of_4 | G_nonstimulated_1908_FS.fcs | 6.4 GB |
| 28sczzzddy v2 | 4_of_4 | G_stimulated_1908_FS.fcs | 5.6 GB |
| **ky4svt2nyw v1** | 5_of_6 | **G_IFNCD3CD8_all_2703.cvw** | 8.8 GB |
| **d432w939nf v3** | 6_of_6 | **G_IFNCD3CD28_FMImaging_2703.cvw** | 9.0 GB |

- **Image channels are included, but only in the two `.cvw` files.** `.cvw` is BD's raw CellView image file.
- Per De Novo Software's FAQ (seen in search results only, so [unverified]), A8/S8 `.cvw` files must be converted to TIFF with the BD CellView Image Extractor in BD FACSChorus. No open reader was found.
- Whether the large `_FS.fcs` files contain image-derived features is [unverified]. The Mendeley file server sits behind a Cloudflare check, so I could not read the headers.
- **Panel:** CD5, CD4, CD8, CD14, CD15, CD19, CD45, CD56, PD-1, PD-L1, plus viability.
  - Overlap with BSCCM: CD14, CD19, CD45, CD56.
  - No CD3 staining (anti-CD3 is used only as the stimulus), and no CD16, CD123 or HLA-DR.
- **Sample:** RBC-lysed whole-blood leukocytes, so granulocytes are included. Cells were cultured 16 h, stimulated or not. Donor count is not stated.
- Publish dates are 2026-04-20 for parts 5–6 and 2026-10-02 for parts 1–4.
- **Verdict:** Usable only if you can obtain the proprietary converter. Cleanet (#1) offers the same instrument in an open TIFF + FCS format with a better panel.

### 5. S-BSST644: image-enabled cell sorting (Schraivogel et al., Science 2022)
- **URL:** https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BSST644 (verified)
- About 106 GB, mostly cell lines. One relevant section: "Red blood cell depleted mouse blood stained with CD19 antibody".
- Whether light-loss/FSC/SSC images are deposited is [unverified]. No licence was stated.
- **Verdict:** Minor. Mouse blood with one marker on BD-prototype optics.

## B. Large label-free leukocyte image sets for self-supervised pretraining

### 6. S-BIAD4278: Remoscope label-free whole blood (Biohub/UCSF, released 2026-10-30) — NEW
- **URL:** https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4278 (HTTP 200)
- 405 nm near-UV brightfield of unstained, unfixed whole blood in flow.
- Scale: 137 datasets (22 healthy donors × 4 devices, plus sepsis and ICU patients), up to 20k frames each, about 9M segmented objects per experiment, about 2.8 TB in total.
- Includes Cellpose-SAM masks and region properties. Labels are patient-level sepsis status only; no markers.
- **Licence:** "CC BY 4.0".
- **Verdict:** A huge cross-device, cross-donor blood brightfield corpus for SSL and donor-shift robustness. However, objects are mostly RBCs and the WBC fraction is small [unverified], and it uses a single illumination. Related: S-BIAD1623 (Remoscope, P. falciparum).

### 7. S-BIAD2344: Blood Cell Painting atlas (Högel-Starck, Timonen, …, Pitkänen; FIMM, released 2025-10-14)
- **URL:** https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2344 (HTTP 200)
- About 50M PBMCs from 390 healthy donors plus 6 AML patients and MOLM-13 cells. Opera Phenix confocal at 40×, 577,256 files.
- Fluorescent Cell Painting dyes (Hoechst, ConA/SYTO14, MitoTracker, WGA/phalloidin). A brightfield channel is [unverified]. No surface markers per cell.
- **Licence:** CC0.
- **Verdict:** Donor-diversity morphology pretraining (390 donors). It is dye-based, not label-free, so the modality gap is large. Same group as DeepIFC.

### 8. Zenodo 3857872: whole-blood RT-DC brightfield (AIDeveloper paper)
- 26.3 GB, CC BY 4.0, published 2020-05-26. Brightfield only, no markers.
- Deformability-cytometry pretraining; overlaps the Guck-lab data you already have.

### 9. Light My Cells challenge (S-BIAD1047)
- 56,984 files of brightfield → fluorescence (generic cell lines, not blood). Found in a BIA search; I did not inspect it in detail.
- Only generic virtual-staining pretraining.

## C. Joint co-expression priors (multicolour/CyTOF on the same cells)
- **FR-FCM-Z2XA** — http://flowrepository.org/id/FR-FCM-Z2XA (page fetched).
  - "Validation of whole blood CyTOF staining using the Fluidigm MDIPA panel and SmartTube cryopreservation", Geanon/Rahman, Mount Sinai; Cytometry A 2021, doi 10.1002/cyto.a.24317.
  - MDIPA is a 30-marker **whole-blood** panel. Its flyer confirms CD3, CD14, CD16, CD19, CD45, CD56, CD123, CD66b; HLA-DR presence is [unverified].
  - It covers granulocytes, so it is a good joint prior with all 8 BSCCM targets.
  - Licence [unverified]. FlowRepository's HTTPS certificate is expired; HTTP works.
  - The companion record FR-FCM-Z2XB returned 503.
- **Cleanet FCS (#1)** is itself a 26-marker joint prior, about 3.5M events across 7 files. It covers 7 of 8 targets; CD16 is missing.
- **OMIP-077** (14-colour whole blood, all principal leukocytes): no public FCS deposit found.
- **FR-FCM-Z73V** (50-colour PBMC): returned 503.

## D. Status updates on items you already know
- **DeepIFC:** still not public.
  - The GitHub repo `timonenv/DeepIFC` has only model checkpoints and a UMAP of 3,600 cells, with no data link.
  - No BIA or Zenodo deposit was found, and the Wiley and bioRxiv pages returned 403.
  - The same group published Blood Cell Painting (#7) as CC0.
- **S-BIAD452:** unchanged (45 files, modified 2023-03).
- **Guck OSF 3zkvw:** confirmed as the data for arXiv 2609.07410.
  - AcCellerator brightfield, 250×80 px, whole blood.
  - Fluorescence-gated labels: CD19/CD3/CD56, CD193/Siglec-8, CD123/CD203c, CD15/CD16/CD66, CD14.
  - About 15.6k training WBCs. No licence was stated in the paper.
- **IFC-SSL-Bench** (arXiv 2610.31848, code at github.com/hciays/IFC-SSL-Bench) only reuses an RBC set and the known immunological-synapse set (BF, F-actin, MHCII, CD3, P-CD3ζ). Not new data.

## Top 5 recommendation
1. **Cleanet A8 (Zenodo 15726118).** Download HD PBMC first (about 2.1 GB). It gives multimarker supervision for CD19, HLA-DR, CD56 and CD123, plus a 26-marker joint prior.
2. **S-BIAD505 (Zeiss CD7, 26 GB).** Brightfield, oblique and phase-gradient channels against CD45/CD3/CD19/CD4/CD8/Siglec-8. Use it for fine-tuning or as an external test of microscope-modality transfer.
3. **FR-FCM-Z2XA (MDIPA whole-blood CyTOF).** A joint co-expression prior covering all 8 targets including granulocytes. Confirm HLA-DR in the panel first.
4. **S-BIAD4278 Remoscope (2.8 TB, CC BY).** Multi-donor, multi-device blood brightfield for SSL and robustness to donor shift. Subsample WBCs.
5. **Zenodo 5656641 (ghost cytometry WBC, 81 GB).** Only if you want a label-free signal with CD16/CD123 on granulocytes. Otherwise use the Cebinelli `.cvw` files only if BD FACSChorus is available.

## Dead ends checked
- DeepIFC data (not released).
- Microsystems & Nanoengineering 2026 SSL leukocyte IFC (PMC13250045): custom brightfield IFC, about 80k unlabeled cells, no data statement.
- Generic ghost-cytometry CML paper (Sci Rep 2025): no data statement found.
- BD CYTO 2025 posters (Kowsley, Tyznik): no public data.
- BD S8 bead set (Zenodo 20937605): beads only, but it documents the 6-channel TIFF layout.
- arXiv 2510.17716 (blood cell clusters, BF + CD45/CD61): no data URL.
- Holotomography lymphocytes (Yoon 2017; BME Frontiers 2021): no deposit found.
- Lens-free hologram WBC (Zenodo 835719): 637 cells per class, NC-ND, no markers.
- Two-photon autofluorescence immune cells (Zenodo 15657646): mouse, 0.16 GB, CD3 only.
- OMIP-077: no FCS deposit found.
- Doan 2020 label-free ALL (PMC7213640): no deposit found.
- HuggingFace: no IFC leukocyte dataset found.
- Zenodo keyword searches on IFC, ImageStream and CellView: nothing else relevant.

**Access limits:**
- bioRxiv and Wiley full texts returned 403.
- PMC sometimes served a bot-check page.
- A curl fetch of the DeepIFC bioRxiv page was blocked by the permission classifier, and I did not try to work around it.
- Mendeley file headers sit behind Cloudflare.
- FlowRepository HTTPS has an expired certificate. HTTP worked, but some records returned 503. Retrying FR-FCM-Z2XB and Z73V later is worthwhile.
- I did not create any notebook item or fact entries (subagent, read-only). The caller should log these with `new-item.sh` / `fact.sh`.
