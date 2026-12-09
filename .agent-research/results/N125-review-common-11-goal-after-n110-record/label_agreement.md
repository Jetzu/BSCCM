# Cross-extraction label agreement (Claude, 2026-12-09; CPU, test-split cells split==2, per draw)
Pearson r between the GOAL labels (targets_v5cx_v10.npz) and alternative extractions of the SAME cells built with different background
models (all in /p/scratch/hai_1421/bsccm/; K031 lineage). Not a reliability estimate (errors are shared), but disagreement = label
uncertainty that no image model can resolve.
| target | draw | v4cx_v10 | v3c_v10 | v5cx_localbg | v5cx_v10cons |
| CD19   | 0 | 1.000 | .426 | .395 | 1.000 |
| CD19   | 1 | 1.000 | .264 | .243 | 1.000 |
| CD56   | 0 | 1.000 | .836 | .666 | .916 |
| CD56   | 1 | 1.000 | .873 | .757 | .935 |
| CD123  | 0/1 | 1.000 | .906/.948 | .868/.916 | .965/.979 |
| HLA-DR | 0/1 | 1.000 | .988/.914 | .984/.762 | .996/.937 |
| grp:CD45 | 1 | .800 | .751 | .683 | .914 |
| CD45, CD14, CD16, CD3 | both | 1.000 | .96-1.00 | .89-1.00 | .97-1.00 |
Reading: CD19 depends almost entirely on the background model (r .24-.43 between equally defensible extractions); CD56 and draw-1
HLA-DR moderately (.67-.76 vs local background). These are exactly the targets that stay at .36-.63 under every model incl. the
same-slide oracle (verify_slide_offsets.md). If the background-model choice is noise, the CD19 ceiling is far below .80 and the mean
over 11 targets cannot reach .80 without changing labels or metric (user ruling). Full reliability measurement = null-label variance on
unstained slides 2/17/19 (assumptions.md addendum (a)), not yet run.
