**N121 missed the preregistered bar. CD56 and CD3 passed in both draws, for 2 of 4 markers against the required 3 of 4.** All eight comparisons passed the FOV-share and reliability thresholds. Draw-1 AUROC fell by .104 for CD19 and .046 for HLA-DR, exceeding the allowed .02 loss. The preregistered outcome is to close the tight-aperture candidate. [Decision CSV](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/sample/qc_decision.csv)

The 48-worker CPU sample reused N118’s registration and 88,000 calibration rows. It reproduced 18,907 valid masks across 18,920 GOAL rows. After dividing both arms and all three aperture outputs by π × 64², **100%** of paired cells in every marker and draw had `|x / cofactor| < 1` for both N121 and v10. Bright ratios are p05 / median / p95 for the upper half of released-positive cells by released unmixed intensity. The channel ratio uses the dominant dye channel and the released, already background-subtracted `shading_corrected` value.

| Draw | Marker | Paired n | FOV share v10 → N121 | AUROC v10 → N121 | Spearman–Brown | Bright n | Channel ratio | Unmixed ratio |
|---|---|---:|---|---|---:|---:|---|---|
| 0 | CD19 | 1,299 | .6081 → .2921 | .7239 → .7505 | .999933 | 65 | .025/.057/.869 | .027/.048/.736 |
| 0 | CD56 | 1,500 | .4222 → .2563 | .9840 → .9821 | .999863 | 10 | .517/.783/1.003 | .528/.636/.737 |
| 0 | HLA-DR | 2,271 | .1848 → .1836 | 1.0000 → 1.0000 | .999977 | 273 | .388/.713/1.043 | .272/.440/.592 |
| 0 | CD3 | 629 | .2549 → .2091 | .9906 → .9859 | .999991 | 50 | .466/.743/.909 | .531/.687/.795 |
| 1 | CD19 | 722 | .4732 → .1644 | .6333 → .5292 | .999661 | 35 | .055/.066/.598 | .048/.064/.546 |
| 1 | CD56 | 2,107 | .3614 → .1454 | .9701 → .9652 | .999862 | 48 | .442/.770/.954 | .526/.748/.936 |
| 1 | HLA-DR | 3,416 | .2563 → .1148 | 1.0000 → .9544 | .999632 | 82 | .110/.737/.912 | .041/.204/.332 |
| 1 | CD3 | 2,968 | .1502 → .1328 | .9944 → .9973 | .999985 | 215 | .601/.767/.871 | .711/.859/.971 |

| Draw / marker | All-19 pooled Pearson, v10 / registered / reversed | Within-FOV Pearson | Pooled Spearman | Within-FOV Spearman |
|---|---|---|---|---|
| 0 CD19 | .390/.612/.601 | .586/.623/.610 | .067/.180/.154 | .231/.168/.140 |
| 0 CD56 | .488/.566/.573 | .578/.572/.580 | .428/.744/.739 | .601/.732/.728 |
| 0 HLA-DR | .527/.516/.518 | .518/.505/.506 | .628/.681/.681 | .648/.679/.679 |
| 0 CD3 | .822/.835/.835 | .843/.844/.843 | .417/.580/.569 | .602/.617/.608 |
| 1 CD19 | .409/.393/.364 | .570/.421/.391 | .166/−.194/−.228 | .299/−.167/−.202 |
| 1 CD56 | .576/.710/.727 | .663/.717/.734 | .261/.609/.602 | .447/.609/.597 |
| 1 HLA-DR | .448/.412/.402 | .490/.416/.405 | .515/.623/.620 | .560/.626/.623 |
| 1 CD3 | .769/.778/.780 | .778/.781/.782 | .491/.574/.556 | .636/.605/.586 |

Independent checks reproduced the primary QC. Each failed draw-1 AUROC included 15 released-positive lymphocytes. Local SIGTERM testing resumed from 264 saved chunks and produced byte-identical outputs. The 412,941-row batch script passed shell syntax checks. The full run, SLURM preemption and training remain untested. No job was submitted. [README and reproduction commands](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/README.md) · [Register](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/n121_register.py) · [Extract](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/n121_extract.py:92) · [QC](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/n121_qc.py:287) · [Batch script](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/n121_full.sbatch)

The sample pixel shards were deleted and the manifest was retained. The [sample directory](/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N121-scale-matched-tight-aperture-labels-n118/codex/sample) contains `labels.npz`, `spectra.csv`, `normalization.csv`, `chunks/manifest.json`, and seven `qc_*.csv` files covering the decision, coverage, metrics, reliability, separation, unit fractions and all-channel bright ratios.
