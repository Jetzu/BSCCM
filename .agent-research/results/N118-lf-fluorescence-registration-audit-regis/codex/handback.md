**N118 missed the preregistered bar.** Zero of four markers passed in both draws, with three required. Between-FOV variance fell in six of eight comparisons. All four registered Pearson gains of at least .03 also cleared .03 with the sign-reversed offsets. [Decision CSV](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/qc_decision.csv:2)

On 48 CPU cores, I estimated 132 shifts across 22 slides, using 422–984 distinct registration crops per slide. Integer shifts ranged from −2 to +1 px vertically and −1 to +6 px horizontally. Extraction processed 88,000 calibration crops and all 18,920 requested GOAL rows. Thirteen GOAL rows failed the phase-mask check. [Shifts and bootstrap CIs](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/registration.csv:2) · [Coverage](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/qc_coverage.csv:2)

Triples are **v10 / registered / sign-reversed**. Split-half Pearson is **registered / sign-reversed**. AUROC is within predicted lymphocytes.

| Draw | Marker | Paired n | Ensemble Pearson | Between-FOV share | Split-half | Separation AUROC |
|---|---|---:|---|---|---|---|
| 0 | CD19 | 1,299 | .390/.524/.488 | .608/.251/.263 | .901/.904 | .724/.760/.754 |
| 0 | CD56 | 1,500 | .488/.378/.305 | .422/.214/.225 | .925/.859 | .984/.980/.984 |
| 0 | HLA-DR | 2,271 | .527/.661/.662 | .185/.192/.192 | .989/.990 | 1.000/1.000/1.000 |
| 0 | CD3 | 629 | .822/.716/.721 | .255/.277/.252 | .882/.895 | .991/.992/.991 |
| 1 | CD19 | 722 | .409/.299/.282 | .473/.199/.190 | .943/.960 | .633/.536/.527 |
| 1 | CD56 | 2,107 | .576/.631/.656 | .361/.168/.173 | .985/.988 | .970/.970/.967 |
| 1 | HLA-DR | 3,416 | .448/.454/.451 | .256/.123/.123 | .986/.985 | 1.000/.954/.953 |
| 1 | CD3 | 2,968 | .769/.810/.813 | .150/.136/.138 | .992/.994 | .994/.996/.997 |

Pooled Pearson for CD3/CD19/CD56, CD45, and CD16 was `.814/.757/.754`, `.778/.614/.607`, `.872/.831/.762` in draw 0 and `.795/.805/.782`, `.661/.393/.383`, `.786/.404/.436` in draw 1. Pooled CD123/HLA-DR/CD14 was `−.289/−.308/−.302` in draw 0 and masked in draw 1. Autofluorescence was `.153/.661/.622` and `.534/.722/.710`. [Per-target and per-slide metrics](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/qc_metrics.csv:2) · [Reliability](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/qc_reliability.csv:2) · [Separation](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/qc_separation.csv:2)

**Files and handback.** [n118_register.py](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/n118_register.py:67) · [n118_extract.py](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/n118_extract.py:29) · [n118_qc.py](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/n118_qc.py:113) · [README and run commands](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/README.md:5)

The 16.6 MB handback also includes [calibration rows](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/calibration_rows.npy), [sample labels](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/labels.npz), [spectra](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/spectra.csv), [normalization](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/normalization.csv), and [418 resumable shards](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/sample/chunks/manifest.json).

**Verified and open.** Resume reused all 418 shards and reproduced the label file byte for byte. All 22 historical N113 v10 scores and counts reproduced. I applied the numeric v10 cofactors to integrated aperture counts and omitted v4’s position detrend from the new labels. Median masks covered 24–29% of the original circle, limiting the contrast from reversing small shifts. The full 412,941-row run and full-pack mask geometry remain untested. [Method and caveats](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N118-lf-fluorescence-registration-audit-regis/codex/README.md:30)
