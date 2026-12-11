# N138 revision 4 handback

All six pfig deliveries were re-rendered in place from five make scripts. I inspected every paper and slide PNG. Worktree root is `/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N138-overview-figures-helma-current-lf-marker/codex/wt`. Integrate `figures/current/` and this N138 results directory, including [20 sourced CSVs](data/) and [six figure folders](figures/).

## Revision 4 findings

- AF1 → Added the maximum common-11 score from each of N128 (0.708036), N132 (0.707931), N134 (0.707359) and N136 (0.708065). N128 and N136 raise the plotted measured maximum. [make_progress.py](../../../figures/current/make_progress.py), [legacy data](data/progress_legacy.csv), [progress figure](figures/BSCCM_progress/)
- CF6 → Classified 43 attempts and eight controls or references, with grey squares for the latter. The caption records the four items without new min8 and the unconfirmed single-seed gains. Identical reused controls appear once. [Min8 data](data/progress_min8.csv), [progress caption](figures/BSCCM_progress/BSCCM_progress.md)
- CF1 → Corrected the relationship between test coverage and the same draw’s label coverage and documented the opposite CD19/CD3 training imbalances. [Setup counts](data/setup.csv)
- CF2 and encoder request → Showed seven plain masked-MSE and seven composite members per direction and renamed the box “Convolutional encoder”. [make_setup.py](../../../figures/current/make_setup.py), [setup recipes](data/setup_head_recipes.csv), [setup figure](figures/BSCCM_setup/)
- CF3 → Described the global map, per-slide scale and both-draw per-channel scaling. The N113 single-draw comparison differs by at most 4.4% per channel. [Setup caption](figures/BSCCM_setup/BSCCM_setup.md)
- CF4 → Specified the additive null-label scope of the ceilings and the conservative CD19 estimate of 0.421. [make_per_marker.py](../../../figures/current/make_per_marker.py), [ceiling data](data/per_marker.csv), [per-marker figure](figures/BSCCM_per_marker/)
- CF5 → Described HLA-DR as low agreement and verified E12 b01 class-loss weight 0.5. The largest b01 correlation difference is CD19, 0.367 versus 0.401. E12 common-11 reproduced 0.700836859738. [make_percell.py](../../../figures/current/make_percell.py), [E12 checks](data/e12_check.csv), [member args](data/e12_members.csv), [16 correlations](data/percell_summary.csv), [b10 figure](figures/BSCCM_percell_b10/), [b01 figure](figures/BSCCM_percell_b01/)
- CF7 → Added the 544/1,091 (49.9%) granulocyte majority baseline and all ten gate sample sizes. [make_celltype.py](../../../figures/current/make_celltype.py), [confusion](data/celltype_confusion.csv), [gate recall](data/celltype_recall.csv), [cell-type figure](figures/BSCCM_celltype/)
- AF2 → Added and tested the optional `table(..., data_dir=...)` argument. [common.py](../../../figures/current/common.py)
- Verification limits. All rev4 values were sourced. E14-wcls0 per-cell predictions and cf150 arrays were unavailable on Helma. The B400 recipes use the N103 counterparts from N110, N130 weights use archived commands, and ten-gate recall uses archived metrics. [Setup evidence](data/setup_head_recipes.csv), [recall provenance](data/celltype_recall.csv)

## Commands and exit codes

```bash
export MPLCONFIGDIR="$TMPDIR/n138_codex/mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python figures/current/make_setup.py       # 0
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python figures/current/make_celltype.py    # 0
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python figures/current/make_per_marker.py  # 0
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python figures/current/make_percell.py     # 0
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python figures/current/make_progress.py     # 0, 0 after legend adjustment
/home/hpc/v181bb/v181bb10/miniforge3/envs/triad/bin/python "$TMPDIR/n138_codex/verify_revision4.py"  # 1 (audit summed both confusion seeds), 0, 0 after filtering to seed 0
rg -n '^Notes:|mean ± s\.d\.' .agent-research/results/N138-*/figures -g '*.md'                  # 1 (no matches); captions 150–288 words
git diff --check                                                                            # 0
```
