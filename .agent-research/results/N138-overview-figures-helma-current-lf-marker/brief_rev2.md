# N138 revision 2 (same worktree, same rules as brief.md; user feedback 2026-12-11)

## 1. `BSCCM_setup`: drop panel a, redesign the model panel (user: "panel a can go"; "make panel b much nicer, I really don't like
the current design")
- Remove the protocol diagram (old panel a). Keep the labelled-test-cells bar chart (becomes panel b). The protocol facts move to the
  caption (b10/b01, inductive SSL on source images only, split-2 test cells, GOAL = min over 8 markers of the direction-mean r).
- Redesign the model diagram (new panel a) from scratch. What the user disliked: oversized near-empty boxes, a huge ensemble box at the
  bottom, arrows going in three directions, a member box naming one architecture (ConvNeXt-L) for a mixed ensemble. Aim for ONE clean
  left-to-right flow in the style of `/home/hpc/v181bb/v181bb10/.claude/skills/paper-figures/examples/arch_triad.py` (read it and
  `pfig/diagram.py`): `group` containers with compact white boxes, pills (`tag`) for shapes/repeat counts, labelled arrows carrying
  tensor shapes, monotone palette, every box sized to its text.
  Suggested structure (adapt to what fits): Input group ([B, 24, 128, 128]; 23 LED patterns + phase) -> Encoder group ("SSL pretraining
  on source-draw images" box -> "fine-tuned CNN encoder" box; family pills with counts: ResNet-50 x4, ConvNeXtV2-T (Cytoland) x2,
  ConvNeXt-S x2, ConvNeXt-B x2, ConvNeXt-L x2, ConvNeXt-B (400-ep SSL) x2) -> pooled feature (per-family widths only if verified from
  code/args) -> Heads group (regression head: 13 targets, masked MSE; note the head variants actually used by members, e.g. two-part
  gate x amplitude / per-FOV offset / panel head in the composite members - verify from result.json args of the E14 members you have
  (E12 members are on Helma; B400 members share the N103 recipe per n110_score.py check()); auxiliary cell-class head 3 / 10 classes,
  CE weight from args, 0 for b01 since N130) -> "Equal-weight mean, 14 members" -> output "8 marker levels per cell".
  The figure must not claim "linear regression" for members whose head is not linear.
- Keep the slide version readable (slide_build may show an overview of the same panels if pfig requires).

## 2. New figure `BSCCM_celltype`: cell-type classifier capabilities (user: "more data that reflects the cell type classifier
capabilities")
Facts (verify): gate labels (`targets_v5cx_v10.npz`: cls3 lymphocyte/granulocyte/monocyte, cls10 = the 10 author gates `gates`) exist
ONLY for draw-0 'all' cells (cls3 9,432; cls10 10,137); draw 1 has none, so the class head cannot be scored on a new draw (the b10
C3 output is untrained, accuracy .31 = chance - do not plot it as a capability). Within-draw capability: the FOV-held-out runs
(`runs/*_fov*/result.json`: `cls3_acc` ~.945-.950, `fine/cls10_balanced_acc` .38-.48, `fine/cls10_recall`; `eval_preds.npz` has `C3`
per evaluated cell). New-draw capability: lineages defined by measured markers, separated by decoded marker predictions (N097:
`bsccm_auroc.csv`, `sep_bsccm.csv`, `auroc_matrix_bsccm.csv`; N098: `n098_pairs.csv`, `n098_multiclass_pairs.csv`,
`n098_ensemble_pairs.csv`, `plot_tb_auroc.csv` with slide controls).
Panels (design; adjust to the data you find, keep every number sourced):
 a. 3-class confusion matrix (row-normalised %, values printed, counts in the .md) of a pre-specified recent FOV-held-out reference run
    (n106_ref_fov_s0; say why in the .md), on held-out-FOV draw-0 gated cells.
 b. 10-gate recall per gate (bars = mean over the FOV-held-out runs of the current recipe family you select a priori, rings = runs;
    name the gates readably; chance line 0.1).
 c. New draw: lineage-pair separability AUROC matrix from decoded markers (N097 matrix; state model + direction averaging).
 d. New draw: T vs B and the other pairs: AUROC of the regression output vs dedicated classification heads (N098), with the slide
    control as reference where the CSV has it.
Split into two figure folders if slide rules require (e.g. `BSCCM_celltype_withindraw` a+b, `BSCCM_celltype_newdraw` c+d).
Caption caveats: within-draw runs train on both draws (not inductive); gates are the dataset authors' fluorescence gates (CD16/CD45/CD3
levels), not morphology labels.

## 3. Output
Re-render everything, update data CSVs (sources), `.md` captions, HANDBACK.md (commands + exit codes, unverified values).
