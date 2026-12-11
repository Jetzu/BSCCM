# N138 revision 3 (small; same worktree and rules)

1. `BSCCM_setup` panel a: the auxiliary cell-class head is INACTIVE in E14-wcls0 - draw 1 has no gate labels (cls3/cls10 = -1 for
   every batch-1 cell in targets_v5cx_v10.npz), so the class loss has nothing to train on in b10, and b01 uses weight 0 since N130.
   Verify this from the targets file and the args; then remove the "Auxiliary cell class" box from the diagram (the heads group keeps
   only the marker regression box) and state in the caption that the class head exists in the code but contributes nothing to E14-wcls0.
2. Merge the two cell-type figures into ONE folder `BSCCM_celltype` with three panels and delete the two old folders:
   a. within-draw 3-class confusion matrix (as now), b. 10-gate recall (as now), c. new draw: the pairs x {regression, heads, regression
   slide control, head slide control} heatmap (as now in newdraw b). Drop the symmetric AUROC matrix (it repeats column "regression" of
   c and shows every value twice). Keep all values sourced; the matrix CSV stays in data/.
3. Re-render all figures, update captions/.md, data CSVs and HANDBACK.md (commands + exit codes).
